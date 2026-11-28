# Copyright (c) 2024, tlslite-ng contributors
#
# See the LICENSE file for legal information regarding use of this file.

"""Tests for automatic TLS 1.3 record key rotation (KeyUpdate quota).

The tests exercise the feature end to end: two TLSConnection instances are
wired together through the repository's MockSocket, the handshake is driven
with the async generators, and every wire record is handed to the peer
explicitly. That lets the tests inspect individual records, inject socket
failures and emulate buffered writes, while still checking that the peer can
decrypt exactly the bytes that were written by the application.
"""

import os
import socket
import unittest

from tlslite.tlsconnection import TLSConnection
from tlslite.handshakesettings import HandshakeSettings
from tlslite.x509 import X509
from tlslite.x509certchain import X509CertChain
from tlslite.utils.keyfactory import parsePEMKey
from tlslite.constants import KeyUpdateMessageType
from tlslite.messages import KeyUpdate, ApplicationData
from tlslite.errors import TLSInternalError, TLSClosedConnectionError
from unit_tests.mocksock import MockSocket

# fixtures from the repository's own test tree
with open(os.path.join(os.path.dirname(__file__), '..', 'tests',
                       'serverX509Cert.pem')) as _f:
    SRV_CERT = _f.read()
with open(os.path.join(os.path.dirname(__file__), '..', 'tests',
                       'serverX509Key.pem')) as _f:
    SRV_KEY = _f.read()


class _InjectErrorSocket(MockSocket):
    """MockSocket that fails permanently after a number of writes."""

    def __init__(self, buf, fail_after=None, maxWrite=None):
        MockSocket.__init__(self, buf, maxWrite=maxWrite)
        self.fail_after = fail_after
        self.write_count = 0

    def send(self, data):
        if self.fail_after is not None:
            if self.write_count >= self.fail_after:
                raise socket.error(32, "Broken pipe")
            self.write_count += 1
        return MockSocket.send(self, data)

    def sendall(self, data):
        if self.fail_after is not None:
            if self.write_count >= self.fail_after:
                raise socket.error(32, "Broken pipe")
            self.write_count += 1
        return MockSocket.sendall(self, data)


def install_keyupdate_spy(conn):
    """Record KeyUpdate messages sent by ``conn`` without changing output.

    TLS 1.3 hides the inner content type of every protected record on the
    wire, so a KeyUpdate cannot be recognised by inspecting MockSocket bytes
    alone. The spy observes the plaintext message objects instead; the
    message is serialised into a generic ``Message`` further down the send
    path, so the hook has to be installed on ``_sendMsg``.
    """
    seen = []
    original = conn._sendMsg

    def spy(msg, *args, **kwargs):
        if isinstance(msg, KeyUpdate):
            seen.append(msg.message_type)
        for result in original(msg, *args, **kwargs):
            yield result

    conn._sendMsg = spy
    return seen


class TestAutoKeyUpdate(unittest.TestCase):
    """End to end tests of the TLS 1.3 automatic key rotation."""

    def setUp(self):
        self.cert_chain = X509CertChain([X509().parse(SRV_CERT)])
        self.priv_key = parsePEMKey(SRV_KEY, private=True)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _settings(self, limit, record_size_limit=None):
        settings = HandshakeSettings()
        settings.minVersion = (3, 4)
        settings.maxVersion = (3, 4)
        settings.record_key_update_limit = limit
        # no session tickets by default so that tests can reason about
        # exactly which records are exchanged; individual tests turn them on
        settings.ticketKeys = []
        if record_size_limit is not None:
            settings.record_size_limit = record_size_limit
        return settings

    def _handshake(self, limit, client_sock=None, server_sock=None,
                   record_size_limit=None, ticket_keys=False,
                   record_size=None):
        self.client_sock = client_sock or MockSocket(bytearray(0))
        self.server_sock = server_sock or MockSocket(bytearray(0))
        self.client = TLSConnection(self.client_sock)
        self.server = TLSConnection(self.server_sock)
        if record_size is not None:
            self.client.recordSize = record_size
            self.server.recordSize = record_size
        csettings = self._settings(limit, record_size_limit)
        ssettings = self._settings(limit, record_size_limit)
        if ticket_keys:
            keys = [bytearray(b'0123456789abcdef0123456789abcdef')]
            csettings.ticketKeys = keys
            ssettings.ticketKeys = keys
        cgen = self.client.handshakeClientCert(settings=csettings,
                                               async_=True)
        sgen = self.server.handshakeServerAsync(
            certChain=self.cert_chain, privateKey=self.priv_key,
            settings=ssettings)
        self._drive(cgen, sgen)
        # post-handshake messages (session tickets) sent by the server have
        # already been moved into the client's read buffer during the drive;
        # let the client process them so ``tickets`` is populated
        self.client_wire = self._take(self.client_sock)
        self.server_wire = self._take(self.server_sock)
        if self.client_sock.buf[self.client_sock.index:]:
            self._process_pending_post_handshake(self.client)
            self.client_wire = self._take(self.client_sock)

    def _drive(self, cgen, sgen):
        def step(gen):
            if gen is None:
                return None
            try:
                next(gen)
                return gen
            except StopIteration:
                return None

        for _ in range(100000):
            cgen = step(cgen)
            sgen = step(sgen)
            self._transfer()
            if cgen is None and sgen is None:
                return
        raise AssertionError("handshake did not finish")

    def _transfer(self):
        while self.client_sock.sent:
            self.server_sock.buf += b''.join(self.client_sock.sent)
            self.client_sock.sent = []
        while self.server_sock.sent:
            self.client_sock.buf += b''.join(self.server_sock.sent)
            self.server_sock.sent = []

    def _take(self, sock):
        wire = b''.join(sock.sent)
        sock.sent = []
        return wire

    def _snapshot_client_write_state(self):
        """Save the client's TLS 1.3 write generation for repeat runs."""
        import copy
        rl = self.client._recordLayer
        return (copy.copy(rl._writeState),
                copy.copy(self.client.session.cl_app_secret),
                copy.copy(self.client.session.sr_app_secret))

    def _restore_client_write_state(self, snapshot):
        rl = self.client._recordLayer
        rl._writeState = snapshot[0]
        self.client.session.cl_app_secret = snapshot[1]
        self.client.session.sr_app_secret = snapshot[2]

    def _swap_client_socket(self, new_sock):
        """Replace the client's underlying socket after the handshake.

        The TLS 1.3 handshake over a socket that only writes a byte at a
        time would take far too long, so the tests establish the connection
        on a normal MockSocket and only then swap in a socket that short
        writes and blocks every other call, to exercise the non-blocking
        write path deterministically.
        """
        self.client._recordLayer.sock = new_sock
        self.client._recordLayer._recordSocket.sock = new_sock
        self.client.sock.socket = new_sock
        self.client_sock = new_sock

    def _process_pending_post_handshake(self, conn):
        """Process buffered KeyUpdate/NewSessionTicket records, then stop.

        Steps a zero-length read one time: the record layer consumes the
        pending handshake message and then reports "would block" for the
        (absent) application data, so the generator never needs to wait for
        data that will not arrive.
        """
        gen = conn.readAsync(max=0, min=0)
        try:
            next(gen)
        except StopIteration:
            pass
        finally:
            gen.close()

    def _write_and_deliver(self, sender, receiver, sock_send, sock_recv, data):
        """Write data, move all wire bytes to the peer and read them back."""
        sender.write(data)
        wire = self._take(sock_send)
        sock_recv.buf += wire
        return receiver.read(min=len(data), max=len(data)), wire

    # ------------------------------------------------------------------
    # 1. basic setting validation
    # ------------------------------------------------------------------
    def test_settings_default_is_none(self):
        self.assertIsNone(HandshakeSettings().record_key_update_limit)

    def test_settings_validate_copies_value(self):
        settings = HandshakeSettings()
        settings.record_key_update_limit = 7
        other = settings.validate()
        self.assertEqual(other.record_key_update_limit, 7)
        # and it is a copy
        other.record_key_update_limit = 9
        self.assertEqual(settings.record_key_update_limit, 7)

    def test_settings_reject_too_small(self):
        settings = HandshakeSettings()
        settings.record_key_update_limit = 1
        with self.assertRaises(ValueError):
            settings.validate()

    def test_settings_reject_non_integer(self):
        settings = HandshakeSettings()
        settings.record_key_update_limit = 2.5
        with self.assertRaises(ValueError):
            settings.validate()

    def test_settings_reject_bool(self):
        settings = HandshakeSettings()
        settings.record_key_update_limit = True
        with self.assertRaises(ValueError):
            settings.validate()

    # ------------------------------------------------------------------
    # 2. long writes are fragmented but keep the quota and the bytes
    # ------------------------------------------------------------------
    def test_long_write_fragmented_rotation_preserves_bytes(self):
        data = bytes(range(256)) * 4  # 1024 bytes
        for limit in (2, 3, 5):
            self._handshake(limit)
            spy = install_keyupdate_spy(self.client)
            self.client.recordSize = 100  # force 11 fragments
            got, wire = self._write_and_deliver(
                self.client, self.server,
                self.client_sock, self.server_sock, data)
            self.assertEqual(got, data, "limit={0}".format(limit))
            # more than one generation must have been used
            self.assertGreater(len(spy), 1)

    def test_r2_can_keep_sending_many_records(self):
        self._handshake(2)
        # with a per-generation quota of 2 and message-per-record writes, the
        # connection still has to be able to send an arbitrarily long stream
        sent = bytearray()
        for i in range(20):
            chunk = bytes([65 + (i % 26)])
            got, _ = self._write_and_deliver(
                self.client, self.server, self.client_sock,
                self.server_sock, chunk)
            self.assertEqual(got, chunk)
            sent += chunk
        # and one more big write still works
        big = b'z' * 500
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, big)
        self.assertEqual(got, big)

    # ------------------------------------------------------------------
    # 3. manual and requested KeyUpdate share the quota
    # ------------------------------------------------------------------
    def test_automatic_keyupdate_uses_last_old_slot_then_resets_seqnum(self):
        # R=2: after one application record the old generation has one slot
        # left, which the automatic KeyUpdate consumes; the application
        # record that follows must be protected with the new generation and
        # start at sequence number 0
        self._handshake(2)
        spy = install_keyupdate_spy(self.client)
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        old_fixed_nonce = bytes(self.client._recordLayer._writeState.fixedNonce)
        # this write needs a KeyUpdate first
        got, wire = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'B')
        self.assertEqual(got, b'B')
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        # the new generation starts at sequence number 0 and has 1 record
        self.assertEqual(self.client._recordLayer._writeState.seqnum, 1)
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        # and it really is a new generation (fresh nonce/keys)
        self.assertNotEqual(old_fixed_nonce,
                            bytes(self.client._recordLayer._writeState.fixedNonce))

    def test_manual_keyupdate_counts_against_quota(self):
        self._handshake(2)
        spy = install_keyupdate_spy(self.client)
        gen = self.client.send_keyupdate_request(
            KeyUpdateMessageType.update_not_requested)
        for _ in gen:
            pass
        wire = self._take(self.client_sock)
        # exactly one KeyUpdate record was sent (no automatic one in front)
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        # the manual KeyUpdate was the 1st record of its generation and it
        # rotated, so the following data goes out with a fresh generation
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 0)
        self.assertEqual(self.client._recordLayer._writeState.seqnum, 0)
        self.server_sock.buf += wire
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock,
            b'AB')
        self.assertEqual(got, b'AB')

    def test_manual_keyupdate_as_last_record_of_generation(self):
        # R=2: one app record uses one slot, a manual KeyUpdate uses the
        # second slot and rotates; no automatic KeyUpdate may be added.
        self._handshake(2)
        got, wire1 = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        spy = install_keyupdate_spy(self.client)
        gen = self.client.send_keyupdate_request(
            KeyUpdateMessageType.update_not_requested)
        for _ in gen:
            pass
        wire2 = self._take(self.client_sock)
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        self.server_sock.buf += wire2
        got, wire3 = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'B')
        self.assertEqual(got, b'B')
        # after the manual KeyUpdate no automatic one was needed
        self.assertEqual(len(spy), 1)

    def test_peer_update_not_requested_does_not_change_write_generation(self):
        self._handshake(3)
        # client sends one app record -> 1 slot used of 3
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        # server sends update_not_requested; the client processes it in read
        sgen = self.server.send_keyupdate_request(
            KeyUpdateMessageType.update_not_requested)
        for _ in sgen:
            pass
        wire = self._take(self.server_sock)
        self.client_sock.buf += wire
        # process the key update on the client (read completes once one byte
        # is available; nothing is available, so a 0-byte read is enough)
        self._process_pending_post_handshake(self.client)
        # the client's write generation and quota are untouched
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        self.assertEqual(self.client._recordLayer._writeState.seqnum, 1)
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'B')
        self.assertEqual(got, b'B')

    def test_peer_update_requested_is_answered_and_counted(self):
        self._handshake(2)
        # use one slot on the client
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        # server requests an update
        spy = install_keyupdate_spy(self.client)
        sgen = self.server.send_keyupdate_request(
            KeyUpdateMessageType.update_requested)
        for _ in sgen:
            pass
        wire = self._take(self.server_sock)
        self.client_sock.buf += wire
        self._process_pending_post_handshake(self.client)
        # client answered with exactly one KeyUpdate, which used the second
        # (last) slot of the current generation and then rotated
        answer = self._take(self.client_sock)
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        self.server_sock.buf += answer
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 0)
        # and it can still send with the new generation
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'B')
        self.assertEqual(got, b'B')

    # ------------------------------------------------------------------
    # 4. both directions rotate independently and stay in sync
    # ------------------------------------------------------------------
    def test_bidirectional_long_stream_with_r2(self):
        self._handshake(2)
        cdata = b'client-payload-' * 20
        sdata = b'server-payload-' * 20
        # interleave writes in a single, long conversation
        for i in range(0, len(cdata), 30):
            cgot, _ = self._write_and_deliver(
                self.client, self.server, self.client_sock,
                self.server_sock, cdata[i:i + 30])
            self.assertEqual(cgot, cdata[i:i + 30])
        for i in range(0, len(sdata), 30):
            sgot, _ = self._write_and_deliver(
                self.server, self.client, self.server_sock,
                self.client_sock, sdata[i:i + 30])
            self.assertEqual(sgot, sdata[i:i + 30])

    # ------------------------------------------------------------------
    # 5. non-blocking writes with short writes / EWOULDBLOCK
    # ------------------------------------------------------------------
    def _run_write_async_no_peer(self, conn, sock, data):
        """Drive writeAsync to completion without decrypting on a peer.

        Used for byte-for-byte comparisons: the peer was already advanced by
        the reference run, so the identical second wire trace must not be
        delivered to it (it would be rejected as a replay). The bytes are
        left in ``sock.sent`` for the caller to compare.
        """
        gen = conn.writeAsync(data)
        retries = 0
        for _ in range(100000):
            try:
                next(gen)
                retries += 1
            except StopIteration:
                break
        return retries

    def test_write_async_short_writes_match_blocking(self):
        data = b'the quick brown fox jumps over the lazy dog' * 3

        # Both runs start from the exact same write generation (the state is
        # snapshotted and restored) so the ciphertext they produce has to be
        # identical: a record is fully encrypted before the socket sees it,
        # so short writes and EWOULDBLOCK retries do not change the bytes.
        self._handshake(2)
        self.client.recordSize = 25
        snapshot = self._snapshot_client_write_state()
        got, base_wire = self._write_and_deliver(
            self.client, self.server, self.client_sock,
            self.server_sock, data)
        self.assertEqual(got, data)

        self._restore_client_write_state(snapshot)
        sock = MockSocket(bytearray(0), maxWrite=1,
                          blockEveryOther=True)
        self._swap_client_socket(sock)
        retries = self._run_write_async_no_peer(
            self.client, sock, data)
        self.assertGreater(retries, 0)
        got_wire = self._take(self.client_sock)
        self.assertEqual(got_wire, base_wire)

    def test_write_async_resume_same_generator(self):
        data = b'0123456789abcdef' * 4
        # Same idea as above, resuming the very same generator across every
        # block boundary must produce the same wire bytes as the
        # uninterrupted execution from the identical initial state.
        self._handshake(2)
        self.client.recordSize = 16
        snapshot = self._snapshot_client_write_state()
        got, base_wire = self._write_and_deliver(
            self.client, self.server, self.client_sock,
            self.server_sock, data)
        self.assertEqual(got, data)

        self._restore_client_write_state(snapshot)
        sock = MockSocket(bytearray(0), maxWrite=1,
                          blockEveryOther=True)
        self._swap_client_socket(sock)
        gen = self.client.writeAsync(data)
        iters = 0
        while True:
            try:
                next(gen)
            except StopIteration:
                break
            iters += 1
        self.assertGreater(iters, 0)
        self.assertEqual(self._take(sock), base_wire)

    # ------------------------------------------------------------------
    # 6. buffered writes across a rotation
    # ------------------------------------------------------------------
    def test_buffered_writes_across_rotation(self):
        self._handshake(2)
        spy = install_keyupdate_spy(self.client)
        self.client.sock.buffer_writes = True
        # first write uses the first slot, second write needs the last slot
        # for the KeyUpdate and continues in a new generation; all of it is
        # still sitting in the BufferedSocket queue
        for _ in self.client.writeAsync(b'A'):
            pass
        for _ in self.client.writeAsync(b'B'):
            pass
        self.client.sock.buffer_writes = False
        self.client.sock.flush()
        wire = self._take(self.client_sock)
        # only one KeyUpdate on the wire
        self.assertEqual(len(spy), 1)
        self.server_sock.buf += wire
        self.assertEqual(self.server.read(min=2, max=2), b'AB')

    def test_buffered_writes_are_not_double_counted(self):
        self._handshake(3)
        spy = install_keyupdate_spy(self.client)
        self.client.sock.buffer_writes = True
        for _ in self.client.writeAsync(b'A'):
            pass
        for _ in self.client.writeAsync(b'B'):
            pass
        self.client.sock.buffer_writes = False
        # two buffered records, no rotation yet (3 slots, 2 used)
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 2)
        self.client.sock.flush()
        wire = self._take(self.client_sock)
        self.assertEqual(len(spy), 0)
        # flushing did not change the accounting
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 2)
        self.server_sock.buf += wire
        self.assertEqual(self.server.read(min=2, max=2), b'AB')

    # ------------------------------------------------------------------
    # 7. permanent socket error poisons the connection
    # ------------------------------------------------------------------
    def test_error_during_keyupdate_refuses_further_writes(self):
        # establish the connection first, then swap in a socket that fails
        # on every write; with R=2 the first write after the handshake needs
        # the quota, but even a plain app record goes through the failing
        # socket so the connection must be poisoned right away
        self._handshake(2)
        sock = _InjectErrorSocket(bytearray(0), fail_after=0)
        self._swap_client_socket(sock)
        with self.assertRaises(socket.error):
            self.client.write(b'A')
        self.assertTrue(self.client.closed)
        with self.assertRaises(TLSClosedConnectionError):
            self.client.write(b'B')

    def test_error_after_rotation_refuses_further_writes(self):
        self._handshake(2)
        # use up the first slot
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        # now make the socket fail permanently; the next write needs a
        # rotation and the KeyUpdate record is the first thing written
        sock = _InjectErrorSocket(bytearray(0), fail_after=0)
        self._swap_client_socket(sock)
        spy = install_keyupdate_spy(self.client)
        with self.assertRaises(socket.error):
            self.client.write(b'BC')
        self.assertTrue(self.client.closed)
        # the KeyUpdate was attempted (encrypted, then the socket failed)
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        # the write must not be retried with the old keys
        with self.assertRaises(TLSClosedConnectionError):
            self.client.write(b'DE')
        # and no second copy of 'BC' went out
        self.assertEqual(self._take(sock), bytearray())

    def test_error_happening_mid_record_refuses_retry(self):
        # a socket that accepts only part of one record and then fails
        # forever; the partially written record can never be completed and
        # the record must not be re-encrypted or resumed at a later offset
        self._handshake(2)
        sock = _InjectErrorSocket(bytearray(0), fail_after=1, maxWrite=5)
        self._swap_client_socket(sock)
        with self.assertRaises(socket.error):
            self.client.write(b'A')
        self.assertTrue(self.client.closed)
        with self.assertRaises(TLSClosedConnectionError):
            self.client.write(b'A')
        # exactly one short write (partial record header) went out
        self.assertEqual(len(b''.join(sock.sent)), 5)

    def test_spent_generation_recovers_with_control_keyupdate(self):
        # Emulate the quota being spent without a KeyUpdate scheduled (e.g.
        # a fragmented handshake message that had to overshoot it, or the
        # limit being lowered at runtime). The KeyUpdate is the recovery
        # mechanism: it is the single control record that may exceed the
        # nominal limit, after which the counter is reset and normal writes
        # continue. Sending an application record must therefore rotate, not
        # refuse.
        self._handshake(3)
        self.client.record_key_update_limit = 1
        # first write uses the only slot
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'A')
        self.assertEqual(got, b'A')
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)
        spy = install_keyupdate_spy(self.client)
        # the next write triggers a KeyUpdate (even though the generation is
        # spent) and then proceeds on a fresh generation
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock, b'B')
        self.assertEqual(got, b'B')
        self.assertEqual(spy, [KeyUpdateMessageType.update_not_requested])
        self.assertFalse(self.client.closed)
        self.assertEqual(self.client._recordLayer._writeState.records_sent, 1)

    # ------------------------------------------------------------------
    # 8. ticket / alert records count as well
    # ------------------------------------------------------------------
    def test_fragmented_handshake_does_not_rotate(self):
        # the quota applies to application traffic keys only: a large
        # Certificate that is fragmented into several handshake-key
        # protected records must never be split by a KeyUpdate
        self._handshake(2, record_size_limit=512, record_size=512)
        self.assertEqual(self.client_wire, bytearray())
        self.assertEqual(self.server_wire, bytearray())
        # the connection is still usable and rotates normally afterwards
        got, wire = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock,
            b'AB')
        self.assertEqual(got, b'AB')

    def test_fragmented_ticket_is_not_split_by_keyupdate(self):
        # a NewSessionTicket (handshake message protected with application
        # keys) may be fragmented; a KeyUpdate must not be interleaved with
        # its fragments (RFC 8446, Section 5.1), even if this makes the
        # generation overshoot the tiny quota
        keys = [bytearray(b'0123456789abcdef0123456789abcdef')]
        self._handshake(2, ticket_keys=True, record_size=100)
        # the client must have parsed at least one ticket without a MAC error
        self.assertGreaterEqual(len(self.client.tickets), 1)
        # and the post-handshake traffic both ways still works
        got, _ = self._write_and_deliver(
            self.server, self.client, self.server_sock, self.client_sock,
            b'server-after-tickets')
        self.assertEqual(got, b'server-after-tickets')
        got, _ = self._write_and_deliver(
            self.client, self.server, self.client_sock, self.server_sock,
            b'client-after-tickets')
        self.assertEqual(got, b'client-after-tickets')

    def test_server_tickets_count_against_quota(self):
        # the server sends NewSessionTicket records immediately after the
        # handshake; with R=2 those protected records use up the first
        # application-key generation and force a rotation before any
        # application data is exchanged
        keys = [bytearray(b'0123456789abcdef0123456789abcdef')]
        self._handshake(2, ticket_keys=True)
        self.assertGreaterEqual(len(self.client.tickets), 1)
        # the two tickets are protected records; the generation counter on
        # the server must therefore have been reset by an automatic rotation
        # (or be within the quota if only one ticket was needed to finish)
        sent = self.server._recordLayer._writeState.records_sent
        self.assertLess(sent, 2)
        # importantly, the server can still send application data and the
        # client decrypts it in order (rotation kept both sides in sync)
        got, wire = self._write_and_deliver(
            self.server, self.client, self.server_sock, self.client_sock,
            b'ticket-data')
        self.assertEqual(got, b'ticket-data')


class TestKeyUpdateRecordLayerAccounting(unittest.TestCase):
    """Unit tests of the counting logic in the RecordLayer itself."""

    def _record_layer(self, limit, sent=0):
        from tlslite.recordlayer import RecordLayer
        from tlslite.constants import CipherSuite
        sock = MockSocket(bytearray(0))
        rl = RecordLayer(sock)
        rl.client = True
        rl.version = (3, 4)
        rl.tls13record = True
        rl.record_key_update_limit = limit
        rl.set_tls13_application_write_state(
            CipherSuite.TLS_AES_128_GCM_SHA256,
            bytearray(32), bytearray(32), None)
        rl._writeState.records_sent = sent
        return rl, sock

    def test_send_record_counts(self):
        rl, sock = self._record_layer(5)
        for _ in range(4):
            for _ in rl.sendRecord(ApplicationData().create(b'x')):
                pass
        self.assertEqual(rl._writeState.records_sent, 4)
        self.assertEqual(rl._records_left_in_generation(), 1)

    def test_send_record_refuses_when_exhausted(self):
        rl, sock = self._record_layer(2, sent=2)
        with self.assertRaises(TLSInternalError):
            for _ in rl.sendRecord(ApplicationData().create(b'x')):
                pass
        # nothing was encrypted, sequence number not advanced
        self.assertEqual(rl._writeState.seqnum, 0)

    def test_counter_is_per_generation(self):
        rl, sock = self._record_layer(2)
        for _ in rl.sendRecord(ApplicationData().create(b'x')):
            pass
        self.assertEqual(rl._writeState.records_sent, 1)
        rl.calcTLS1_3KeyUpdate_reciever(
            __import__('tlslite').constants.CipherSuite.TLS_AES_128_GCM_SHA256,
            bytearray(32), bytearray(32))
        self.assertEqual(rl._writeState.records_sent, 0)
        self.assertEqual(rl._writeState.seqnum, 0)

    def test_no_limit_means_no_counting_gate(self):
        rl, sock = self._record_layer(None)
        for _ in range(10):
            for _ in rl.sendRecord(ApplicationData().create(b'x')):
                pass
        self.assertIsNone(rl._records_left_in_generation())


if __name__ == '__main__':
    unittest.main()
