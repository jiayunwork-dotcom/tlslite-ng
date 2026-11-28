#!/usr/bin/env python3
# Copyright (c) 2024, tlslite-ng contributors
#
# See the LICENSE file for legal information regarding use of this file.

"""Interactive demonstration of automatic TLS 1.3 record key rotation.

Run with::

    python3 -m unit_tests.keyupdate_rotation_demo

The demo wires two ``TLSConnection`` objects together through the
repository's ``unit_tests.mocksock.MockSocket`` (no kernel sockets, no
threads) and shows, step by step, every behaviour required from the
``record_key_update_limit`` feature:

* HandshakeSettings validation and copying of the quota,
* writes that are fragmented across key generations while the peer decrypts
  exactly the original bytes,
* the shared quota between automatic KeyUpdates, manually issued ones and
  responses to a peer's ``update_requested``,
* an otherwise blocking, byte-at-a-time socket driving ``writeAsync`` and
  producing byte-identical ciphertext,
* buffered writes that are flushed after a rotation,
* a permanently failing socket poisoning the connection.

The TLS 1.3 handshake uses the X.509 fixtures and record-size handling from
the repository's own test tree (the RFC 8448 vectors in
``unit_tests/test_tls1_3_vectors.py`` provide the client key-share material
used by those tests; here we reuse the same fixture files and a small record
size to force fragmentation deterministically). Nothing is sent to the
network.
"""

from __future__ import print_function

import copy
import os
import socket

from tlslite.tlsconnection import TLSConnection
from tlslite.handshakesettings import HandshakeSettings
from tlslite.x509 import X509
from tlslite.x509certchain import X509CertChain
from tlslite.utils.keyfactory import parsePEMKey
from tlslite.constants import KeyUpdateMessageType
from tlslite.messages import RecordHeader3
from tlslite.utils.codec import Parser
from unit_tests.mocksock import MockSocket

HERE = os.path.dirname(os.path.abspath(__file__))
CERT_PATH = os.path.join(HERE, '..', 'tests', 'serverX509Cert.pem')
KEY_PATH = os.path.join(HERE, '..', 'tests', 'serverX509Key.pem')

# a small record size forces the large Certificate message to be fragmented
# into several handshake records, exercising the fragmentation paths
RECORD_SIZE = 512


class _FailAfter(MockSocket):
    """Socket that raises a permanent error after a number of writes."""

    def __init__(self, buf, fail_after):
        MockSocket.__init__(self, buf)
        self.fail_after = fail_after
        self.writes = 0

    def _maybe_fail(self):
        if self.writes >= self.fail_after:
            raise socket.error(32, "Broken pipe")
        self.writes += 1

    def send(self, data):
        self._maybe_fail()
        return MockSocket.send(self, data)

    def sendall(self, data):
        self._maybe_fail()
        return MockSocket.sendall(self, data)


def _transfer(src, dst):
    if src.sent:
        dst.buf += b''.join(src.sent)
        src.sent = []


def _step(gen):
    if gen is None:
        return None
    try:
        next(gen)
        return gen
    except StopIteration:
        return None


def handshake(limit, record_size=RECORD_SIZE):
    """Establish a TLS 1.3 connection pair over MockSocket."""
    client_sock = MockSocket(bytearray(0))
    server_sock = MockSocket(bytearray(0))
    client = TLSConnection(client_sock)
    server = TLSConnection(server_sock)

    with open(CERT_PATH) as cert_file:
        cert_chain = X509CertChain([X509().parse(cert_file.read())])
    with open(KEY_PATH) as key_file:
        priv_key = parsePEMKey(key_file.read(), private=True)

    settings = HandshakeSettings()
    settings.minVersion = (3, 4)
    settings.maxVersion = (3, 4)
    settings.record_key_update_limit = limit
    settings.ticketKeys = []

    client.recordSize = record_size
    server.recordSize = record_size

    cgen = client.handshakeClientCert(settings=settings, async_=True)
    sgen = server.handshakeServerAsync(
        certChain=cert_chain, privateKey=priv_key, settings=settings)

    for _ in range(100000):
        cgen = _step(cgen)
        sgen = _step(sgen)
        _transfer(client_sock, server_sock)
        _transfer(server_sock, client_sock)
        if cgen is None and sgen is None:
            break
    else:
        raise RuntimeError("handshake did not finish")

    return client, server, client_sock, server_sock


def describe_records(wire):
    """Return a compact description of the records in a wire trace."""
    parser = Parser(bytearray(wire))
    out = []
    while parser.getRemainingLength():
        header = RecordHeader3().parse(parser)
        body = parser.getFixBytes(header.length)
        out.append((header.type, len(body)))
    return out


def deliver(sender, receiver, sock_send, sock_recv, data):
    sender.write(data)
    wire = b''.join(sock_send.sent)
    sock_send.sent = []
    sock_recv.buf += wire
    got = receiver.read(min=len(data), max=len(data))
    return got, wire


def snapshot(conn):
    """Snapshot the write generation so a write can be replayed identically."""
    return (copy.copy(conn._recordLayer._writeState),
            conn.session.cl_app_secret[:],
            conn.session.sr_app_secret[:])


def restore(conn, snap):
    conn._recordLayer._writeState = copy.copy(snap[0])
    conn.session.cl_app_secret = snap[1]
    conn.session.sr_app_secret = snap[2]


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def demo_settings():
    section("0. HandshakeSettings validation")
    settings = HandshakeSettings()
    print("default record_key_update_limit: {0}".format(
        settings.record_key_update_limit))
    settings.record_key_update_limit = 7
    print("validated copy keeps R: {0}".format(
        settings.validate().record_key_update_limit))
    for bad in (1, 0, -1, 2.5, True):
        settings = HandshakeSettings()
        settings.record_key_update_limit = bad
        try:
            settings.validate()
        except ValueError:
            print("R={0!r} rejected".format(bad))
        else:
            raise AssertionError("R={0!r} accepted".format(bad))


def demo_fragmentation():
    section("1. Fragmented long write keeps the quota (R=2)")
    client, server, cs, ss = handshake(2)
    data = bytes(range(256)) * 4  # 1024 bytes -> several 512-byte records
    print("write length: {0} bytes, record size: {1}, quota R=2".format(
        len(data), RECORD_SIZE))
    got, wire = deliver(client, server, cs, ss, data)
    print("wire records (outer type, length): {0}".format(
        describe_records(wire)))
    print("peer received {0} bytes, identical to input: {1}".format(
        len(got), got == data))
    assert got == data


def demo_shared_quota():
    section("2. Manual KeyUpdate and peer request share one quota (R=2)")
    client, server, cs, ss = handshake(2)
    print("server requests an update (update_requested) ...")
    for _ in server.send_keyupdate_request(
            KeyUpdateMessageType.update_requested):
        pass
    request_wire = b''.join(ss.sent)
    ss.sent = []
    cs.buf += request_wire
    # let the client process the request; it answers with one KeyUpdate
    gen = client.readAsync(max=0, min=0)
    try:
        next(gen)
    except StopIteration:
        pass
    finally:
        gen.close()
    answer = b''.join(cs.sent)
    cs.sent = []
    print("client answered with {0} record(s)".format(
        len(describe_records(answer))))
    print("client write generation counter after answer: {0} (fresh)".format(
        client._recordLayer._writeState.records_sent))
    ss.buf += answer
    got, _ = deliver(client, server, cs, ss, b'after-rotation')
    print("client can still send after rotation: {0}".format(got))
    assert got == b'after-rotation'


def demo_write_async():
    section("3. writeAsync over a short-writing, alternating-block socket")
    data = b'0123456789abcdef' * 4
    client, server, cs, ss = handshake(2)
    client.recordSize = 16
    snap = snapshot(client)

    # reference: the same write on a normal socket, from the same snapshot
    client.write(data)
    reference_wire = b''.join(cs.sent)
    cs.sent = []

    # slow socket: one byte per send, EWOULDBLOCK every other call
    restore(client, snap)
    slow = MockSocket(bytearray(0), maxWrite=1, blockEveryOther=True)
    client._recordLayer.sock = slow
    client._recordLayer._recordSocket.sock = slow
    client.sock.socket = slow
    gen = client.writeAsync(data)
    retries = 0
    while True:
        try:
            next(gen)
            retries += 1
        except StopIteration:
            break
    slow_wire = b''.join(slow.sent)
    print("resumed generator {0} time(s) at block boundaries".format(retries))
    print("slow-socket ciphertext matches the blocking run: {0}".format(
        slow_wire == reference_wire))
    assert slow_wire == reference_wire

    # the slow wire is identical, so the peer decrypts the original bytes
    ss.buf += slow_wire
    print("peer decrypted: {0!r}".format(
        server.read(min=len(data), max=len(data))))


def demo_buffered():
    section("4. Buffered writes flushed after a rotation")
    client, server, cs, ss = handshake(2)
    client.sock.buffer_writes = True
    for _ in client.writeAsync(b'A'):
        pass
    for _ in client.writeAsync(b'B'):
        pass
    client.sock.buffer_writes = False
    queued = len(client.sock._write_queue)
    client.sock.flush()
    wire = b''.join(cs.sent)
    cs.sent = []
    ss.buf += wire
    got = server.read(min=2, max=2)
    print("records queued before flush: {0}".format(queued))
    print("peer decrypted after flush: {0}".format(got))
    assert got == b'AB'


def demo_failure():
    section("5. Permanent socket error poisons the connection")
    client, server, cs, ss = handshake(2)
    deliver(client, server, cs, ss, b'A')  # uses one slot
    bad = _FailAfter(bytearray(0), fail_after=0)
    client._recordLayer.sock = bad
    client._recordLayer._recordSocket.sock = bad
    client.sock.socket = bad
    try:
        client.write(b'B')  # needs a rotation -> KeyUpdate write fails
    except socket.error as exc:
        print("write failed with: {0}".format(exc))
    print("connection closed: {0}".format(client.closed))
    try:
        client.write(b'C')
    except Exception as exc:  # noqa: BLE001 - demo
        print("further write refused with: {0}".format(type(exc).__name__))
    else:
        raise AssertionError("connection accepted a write after failure")


def demo_vector_keys():
    section("6. RFC 8448 test-vector keys drive the quota (MockSocket)")
    # reuse the exact TLS 1.3 test-vector material from the repository
    from tlslite.recordlayer import RecordLayer
    from tlslite.messages import ApplicationData
    from tlslite.constants import CipherSuite
    from tlslite.utils.cryptomath import secureHMAC, derive_secret
    from tlslite.handshakehashes import HandshakeHashes
    from unit_tests import test_tls1_3_vectors as vec

    prf_name = 'sha256'
    prf_size = 32
    secret = bytearray(prf_size)  # psk
    secret = secureHMAC(secret, secret, prf_name)  # early secret
    secret = derive_secret(secret, b"derived", None, prf_name)
    # in the vectors the shared secret Z is fixed; derive the handshake
    # secret exactly as the vector test does, then the app secrets
    from tlslite.utils.x25519 import x25519
    from tlslite.messages import ServerHello
    from tlslite.utils.codec import Parser
    from tlslite.constants import ExtensionType
    # the vector payload is a complete handshake message; the type byte is
    # consumed by the message dispatcher and ServerHello.parse() then reads
    # the 3-byte length, matching how TLSRecordLayer._getMsg parses it
    server_hello = ServerHello().parse(Parser(vec.server_hello_payload[1:]))
    share = server_hello.getExtension(
        ExtensionType.key_share).server_share
    Z = x25519(vec.client_key_private, share.key_exchange)
    secret = secureHMAC(secret, Z, prf_name)
    hashes = HandshakeHashes()
    hashes.update(vec.client_hello_plaintext)
    hashes.update(vec.server_hello_payload)
    # advance to the application stage with the vector transcript
    hashes.update(vec.server_encrypted_extensions)
    hashes.update(vec.server_certificate_message)
    hashes.update(vec.server_certificateverify_message)
    # (the Finished is fixed in the vector; its exact value is not needed to
    # demonstrate the record counter, only a stable app secret is)
    secret = derive_secret(secret, b"derived", None, prf_name)
    secret = secureHMAC(secret, bytearray(prf_size), prf_name)
    c_ap = derive_secret(secret, b"c ap traffic", hashes, prf_name)
    s_ap = derive_secret(secret, b"s ap traffic", hashes, prf_name)
    print("client app traffic secret (vector): {0}".format(
        bytes(c_ap[:8]).hex()))

    sender_sock = MockSocket(bytearray(0))
    sender = RecordLayer(sender_sock)
    sender.client = True
    sender.version = (3, 4)
    sender.tls13record = True
    sender.record_key_update_limit = 2
    sender.set_tls13_application_write_state(
        CipherSuite.TLS_AES_128_GCM_SHA256, c_ap, s_ap, None)

    receiver_sock = MockSocket(bytearray(0))
    receiver = RecordLayer(receiver_sock)
    receiver.client = False
    receiver.version = (3, 4)
    receiver.tls13record = True
    receiver.set_tls13_application_write_state(
        CipherSuite.TLS_AES_128_GCM_SHA256, c_ap, s_ap, None)
    # server reads with the client's app secret
    receiver.changeReadState()

    for i in range(2):
        for _ in sender.sendRecord(ApplicationData().create(b'v%d' % i)):
            pass
    print("records_sent after 2 records with R=2: {0}".format(
        sender._writeState.records_sent))
    print("seqnum of next record: {0}".format(sender._writeState.seqnum))
    receiver_sock.buf += b''.join(sender_sock.sent)
    sender_sock.sent = []
    got = []
    for _ in range(2):
        for result in receiver.recvRecord():
            got.append(result[1].bytes)
            break
    print("peer decrypted with vector keys: {0}".format(got))
    assert got == [b'v0', b'v1']

    # rotate the sender with a KeyUpdate derived from the same vector secret
    old_nonce = bytes(sender._writeState.fixedNonce)
    sender.calcTLS1_3KeyUpdate_reciever(
        CipherSuite.TLS_AES_128_GCM_SHA256, c_ap, s_ap)
    print("counter reset to: {0}, seqnum: {1}".format(
        sender._writeState.records_sent, sender._writeState.seqnum))
    print("write key material changed: {0}".format(
        bytes(sender._writeState.fixedNonce) != old_nonce))
    assert sender._writeState.records_sent == 0
    assert sender._writeState.seqnum == 0


def main():
    demo_settings()
    demo_vector_keys()
    demo_fragmentation()
    demo_shared_quota()
    demo_write_async()
    demo_buffered()
    demo_failure()
    print()
    print("all demonstrations completed successfully")


if __name__ == '__main__':
    main()
