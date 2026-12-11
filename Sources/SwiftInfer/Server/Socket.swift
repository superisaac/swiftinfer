// BSD sockets, the only transport (plan decision D-10 and section 7.11). Foundation on macOS does not re-export the socket
// calls, so this folder — and only this folder — imports Darwin (a system module, not a dependency; scripts/check-imports.sh
// allows it here and nowhere else).
//
// One thread per connection. Every read and write has a timeout, a vanished client is an EPIPE error and not a signal, and a
// partial write is retried until the whole buffer is out. Nothing here parses HTTP; that is HTTPRequest's job.

import Foundation
import Darwin

public enum SocketError: Error, Equatable, CustomStringConvertible {
    case system(String, code: Int32)
    case closed
    case timedOut(String)
    case badAddress(String)

    public var description: String {
        switch self {
        case .system(let what, let code): return "\(what) failed: \(String(cString: strerror(code))) (\(code))"
        case .closed: return "the peer closed the connection"
        case .timedOut(let what): return "\(what) timed out"
        case .badAddress(let address): return "cannot parse the address \(address)"
        }
    }
}

/// A file descriptor with the options the server needs: no SIGPIPE, no Nagle, and read and write timeouts.
public final class Socket: @unchecked Sendable {
    public let fd: Int32
    public let peer: String

    init(fd: Int32, peer: String = "") throws {
        self.fd = fd
        self.peer = peer
        var one: Int32 = 1
        // A write to a socket the client has closed must return EPIPE; without this it raises SIGPIPE and kills the process.
        guard setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size)) == 0 else {
            let code = errno; Darwin.close(fd)
            throw SocketError.system("setsockopt(SO_NOSIGPIPE)", code: code)
        }
        guard setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size)) == 0 else {
            let code = errno; Darwin.close(fd)
            throw SocketError.system("setsockopt(TCP_NODELAY)", code: code)
        }
    }

    /// Listens on `host:port`. `host` defaults to loopback; `0.0.0.0` is explicit (the caller is warned).
    public static func listen(host: String, port: UInt16, backlog: Int32 = 64) throws -> Socket {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw SocketError.system("socket", code: errno) }
        var reuse: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        guard inet_pton(AF_INET, host, &address.sin_addr) == 1 else {
            Darwin.close(fd)
            throw SocketError.badAddress(host)
        }
        let bound = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bound == 0 else { let code = errno; Darwin.close(fd); throw SocketError.system("bind", code: code) }
        guard Darwin.listen(fd, backlog) == 0 else { let code = errno; Darwin.close(fd); throw SocketError.system("listen", code: code) }
        return try Socket(fd: fd, peer: "listen")
    }

    /// The port actually bound (useful when 0 was requested).
    public var port: UInt16 {
        var address = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let result = withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(fd, $0, &length) }
        }
        return result == 0 ? UInt16(bigEndian: address.sin_port) : 0
    }

    public func accept() throws -> Socket {
        var address = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let client = withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.accept(fd, $0, &length) }
        }
        guard client >= 0 else { throw SocketError.system("accept", code: errno) }
        var text = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
        inet_ntop(AF_INET, &address.sin_addr, &text, socklen_t(INET_ADDRSTRLEN))
        let bytes = text.map { UInt8(bitPattern: $0) }.prefix { $0 != 0 }
        return try Socket(fd: client, peer: String(decoding: bytes, as: UTF8.self))
    }

    public func setTimeout(seconds: Int, forWriting: Bool) {
        var value = timeval(tv_sec: seconds, tv_usec: 0)
        _ = setsockopt(fd, SOL_SOCKET, forWriting ? SO_SNDTIMEO : SO_RCVTIMEO, &value,
                       socklen_t(MemoryLayout<timeval>.size))
    }

    /// Reads up to `count` bytes. Returns 0 at a clean end of stream; a timeout is a typed error.
    public func read(into buffer: UnsafeMutableRawPointer, count: Int) throws -> Int {
        while true {
            let n = Darwin.read(fd, buffer, count)
            if n > 0 { return n }
            if n == 0 { return 0 }
            if errno == EINTR { continue }
            if errno == EAGAIN || errno == EWOULDBLOCK { throw SocketError.timedOut("read") }
            throw SocketError.system("read", code: errno)
        }
    }

    public func readSome(maximum: Int = 16 * 1024) throws -> Data {
        var data = Data(count: maximum)
        let n = try data.withUnsafeMutableBytes { try read(into: $0.baseAddress!, count: maximum) }
        return data.prefix(n)
    }

    /// Writes all of `data`, retrying a partial write. A closed peer is `EPIPE`, a timeout is typed.
    public func writeAll(_ data: Data) throws {
        try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            var offset = 0
            while offset < bytes.count {
                let n = Darwin.write(fd, bytes.baseAddress!.advanced(by: offset), bytes.count - offset)
                if n > 0 { offset += n; continue }
                if n < 0 && errno == EINTR { continue }
                if n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) { throw SocketError.timedOut("write") }
                if n < 0 && errno == EPIPE { throw SocketError.closed }
                throw SocketError.system("write", code: errno)
            }
        }
    }

    public func close() {
        _ = Darwin.close(fd)
    }
}
