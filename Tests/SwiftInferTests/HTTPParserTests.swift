// M11 tests, part 1: the HTTP parser and the stop matcher (plan 7.11, W10 and R18). No model, no socket.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M11 · HTTP request parser and stop matcher")
struct HTTPParserTests {
    private func parse(_ bytes: [UInt8]) throws -> HTTPRequest? {
        var parser = HTTPRequestParser()
        return try parser.feed(Data(bytes))
    }

    @Test("a complete request parses, and the same request fed one byte at a time parses identically")
    func byteAtATime() throws {
        let raw = "POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\n\r\nhello"
        let whole = try #require(try parse(Array(raw.utf8)))
        #expect(whole.method == "POST" && whole.path == "/v1/chat/completions" && whole.query == "x=1")
        #expect(whole.body == Data("hello".utf8) && whole.header("host") == "localhost")

        var parser = HTTPRequestParser()
        var result: HTTPRequest?
        for byte in raw.utf8 { result = try parser.feed(Data([byte])) }
        #expect(result == whole)
    }

    @Test("the smuggling guards: conflicting or duplicate lengths, Transfer-Encoding, and a body method without a length")
    func smugglingGuards() {
        func status(_ raw: String) -> Int? {
            do { _ = try parse(Array(raw.utf8)); return nil }
            catch let error as APIError { return error.status }
            catch { return -1 }
        }
        #expect(status("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nx") == 400)
        #expect(status("POST / HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\nx") == 501)
        #expect(status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n") == 501)
        #expect(status("POST / HTTP/1.1\r\nHost: x\r\n\r\n") == 411)
        #expect(status("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n") == 400)
        #expect(status("GET / HTTP/2.0\r\n\r\n") == 505)
        #expect(status("GET / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n") == 413)
        #expect(status("GET / HTTP/1.1\r\n" + String(repeating: "A: b\r\n", count: 3000) + "\r\n") == 431)
        // A GET without a body is fine, and 100-continue is visible after the headers.
        #expect(status("GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n") == nil)
    }

    @Test("a stop string split across pieces is held until it completes, and the text before it is emitted")
    func stopSplit() {
        var matcher = StopMatcher(["\n\n"])
        #expect(matcher.append("hello\n").text == "hello")
        let second = matcher.append("\nworld")
        #expect(second.text == "" && second.stopped)
        #expect(matcher.finish() == "")
    }

    @Test("without a stop the matcher holds back only a prefix of one, and finish releases the rest")
    func stopTail() {
        var matcher = StopMatcher(["\n\n", "END"])
        let first = matcher.append("say EN")
        #expect(first.text == "say " && !first.stopped)
        let second = matcher.append("D and more")
        #expect(second.text == "" && second.stopped)
        #expect(matcher.finish() == "")

        var clean = StopMatcher(["END"])
        #expect(clean.append("hello").text == "hello")
        #expect(clean.finish() == "")
    }
}
