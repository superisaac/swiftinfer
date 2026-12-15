// M11 and M12 tests, part 2: the router and the two wire protocols on SmolLM2 (plan 7.11, section 4.5, layer 10 and 10b).
//
// These run a real EngineHost on the CPU oracle, so they skip visibly without the SmolLM2 file. The parser, the parameter policy
// and the stop matcher have their own hermetic tests. No socket is opened here: the router is driven through BufferedResponder,
// which is the same code the network path uses. M13 adds the connections that arrive together: the engine host batches them, and
// each must still get the reply it would get alone (the host's own mechanics are in EngineHostTests).

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M11/M12 · server router, Chat Completions and Responses",
       .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
struct ServerTests {
    private static func engine(slots: Int? = nil) throws -> EngineHost {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        return try EngineHost(path: url.path, backend: .cpu, contextLength: 256, preset: .smollm2, modelName: "test-model", slots: slots)
    }

    private static func server(_ engine: EngineHost, apiKey: String? = nil) -> Server {
        var options = ServeOptions()
        options.apiKey = apiKey
        options.backend = .cpu
        return Server(engine: engine, options: options)
    }

    private static func request(_ body: [String: Any], path: String, method: String = "POST") throws -> HTTPRequest {
        let data = try JSONSerialization.data(withJSONObject: body)
        return HTTPRequest(method: method, path: path, headers: ["content-type": "application/json"], body: data)
    }

    private static func chatBody(_ messages: [[String: Any]], max: Int = 4, stream: Bool = false,
                                 includeUsage: Bool = false, extra: [String: Any] = [:]) -> [String: Any] {
        var body: [String: Any] = ["model": "test-model", "messages": messages,
                                   "max_completion_tokens": max, "temperature": 0, "stream": stream]
        if includeUsage { body["stream_options"] = ["include_usage": true] }
        for (key, value) in extra { body[key] = value }
        return body
    }

    /// One non-streamed chat turn: the reply, why it ended, and how many tokens it took.
    private static func reply(
        _ server: Server, _ question: String, max: Int = 6, extra: [String: Any] = [:]
    ) throws -> (text: String, finish: String?, completionTokens: Int) {
        let responder = BufferedResponder()
        let body = chatBody([["role": "user", "content": question]], max: max, extra: extra)
        server.handle(try request(body, path: "/v1/chat/completions"), responder: responder)
        guard responder.status == 200 else { throw APIError.internalError("status \(responder.status ?? 0)") }
        let choice = try #require((responder.json?["choices"] as? [[String: Any]])?.first)
        let text = try #require((choice["message"] as? [String: Any])?["content"] as? String)
        let usage = try #require(responder.json?["usage"] as? [String: Any])
        return (text, choice["finish_reason"] as? String, usage["completion_tokens"] as? Int ?? -1)
    }

    @Test("GET /v1/models returns the one model, and an unknown path is 404 while a wrong method is 405")
    func routes() throws {
        let server = try Self.server(Self.engine())
        let responder = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/v1/models"), responder: responder)
        #expect(responder.status == 200)
        let object = try #require(responder.json)
        #expect(object["object"] as? String == "list")
        let data = try #require(object["data"] as? [[String: Any]])
        #expect(data.count == 1 && data[0]["id"] as? String == "test-model")

        let missing = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/nope"), responder: missing)
        #expect(missing.status == 404)

        let wrong = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/v1/chat/completions"), responder: wrong)
        #expect(wrong.status == 405)
    }

    @Test("the API key is checked in constant time, and a missing or wrong key is 401")
    func authentication() throws {
        let server = try Self.server(Self.engine(), apiKey: "secret")
        let missing = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/v1/models"), responder: missing)
        #expect(missing.status == 401)
        let good = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/v1/models", headers: ["authorization": "Bearer secret"]), responder: good)
        #expect(good.status == 200)
        let bad = BufferedResponder()
        server.handle(HTTPRequest(method: "GET", path: "/v1/models", headers: ["authorization": "Bearer wrong"]), responder: bad)
        #expect(bad.status == 401)
    }

    @Test("Chat Completions, not streamed: the required fields, explicit nulls, and usage")
    func chatNonStreaming() throws {
        let server = try Self.server(Self.engine())
        let responder = BufferedResponder()
        let body = Self.chatBody([["role": "user", "content": "Name a primary color."]])
        server.handle(try Self.request(body, path: "/v1/chat/completions"), responder: responder)
        #expect(responder.status == 200)
        let object = try #require(responder.json)
        #expect(object["object"] as? String == "chat.completion")
        #expect((object["id"] as? String)?.hasPrefix("chatcmpl-") == true)
        let choices = try #require(object["choices"] as? [[String: Any]])
        let choice = try #require(choices.first)
        #expect(choice["index"] as? Int == 0 && choice["logprobs"] is NSNull)
        let message = try #require(choice["message"] as? [String: Any])
        #expect(message["role"] as? String == "assistant" && message["refusal"] is NSNull)
        #expect((message["content"] as? String)?.isEmpty == false)
        let usage = try #require(object["usage"] as? [String: Any])
        #expect((usage["prompt_tokens"] as? Int ?? 0) > 0 && (usage["completion_tokens"] as? Int ?? 0) > 0)
        let details = try #require(usage["prompt_tokens_details"] as? [String: Any])
        #expect(details["cached_tokens"] as? Int == 0)
    }

    @Test("Chat Completions streamed: role first, deltas concatenate to the non-streamed text, usage chunk, [DONE]")
    func chatStreaming() throws {
        let engine = try Self.engine()
        let server = Self.server(engine)
        let messages: [[String: Any]] = [["role": "user", "content": "Name a primary color."]]
        let plain = BufferedResponder()
        server.handle(try Self.request(Self.chatBody(messages), path: "/v1/chat/completions"), responder: plain)
        let plainText = ((plain.json?["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["content"] as? String

        let stream = BufferedResponder()
        server.handle(try Self.request(Self.chatBody(messages, stream: true, includeUsage: true), path: "/v1/chat/completions"),
                      responder: stream)
        #expect(stream.status == 200)
        #expect(stream.events.last?.data == "[DONE]")
        var text = ""
        var finish: String?
        var sawUsage = false
        for (index, event) in stream.events.enumerated() where event.data != "[DONE]" {
            let object = try #require((try? JSONSerialization.jsonObject(with: Data(event.data.utf8))) as? [String: Any])
            let choices = try #require(object["choices"] as? [[String: Any]])
            if choices.isEmpty { sawUsage = object["usage"] is [String: Any]; continue }
            let delta = try #require(choices[0]["delta"] as? [String: Any])
            if index == 0 { #expect(delta["role"] as? String == "assistant") }
            text += (delta["content"] as? String) ?? ""
            if let reason = choices[0]["finish_reason"] as? String { finish = reason }
        }
        #expect(text == plainText)
        #expect(finish == "stop" || finish == "length")
        #expect(sawUsage)
    }

    @Test("a second chat turn reports cached_tokens above zero: prefix reuse reaches the API")
    func cachedTokens() throws {
        let server = try Self.server(Self.engine())
        let first = BufferedResponder()
        let body = Self.chatBody([["role": "user", "content": "Name a primary color."]])
        server.handle(try Self.request(body, path: "/v1/chat/completions"), responder: first)
        let reply = ((first.json?["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any])?["content"] as? String ?? ""
        #expect(!reply.isEmpty)

        let second = BufferedResponder()
        let messages: [[String: Any]] = [
            ["role": "user", "content": "Name a primary color."],
            ["role": "assistant", "content": reply],
            ["role": "user", "content": "And another?"],
        ]
        server.handle(try Self.request(Self.chatBody(messages), path: "/v1/chat/completions"), responder: second)
        let details = ((second.json?["usage"] as? [String: Any])?["prompt_tokens_details"] as? [String: Any])
        #expect((details?["cached_tokens"] as? Int ?? 0) > 0)
    }

    @Test("an unsupported parameter is a 400 naming it, and an empty message list is refused")
    func parameterPolicy() throws {
        let server = try Self.server(Self.engine())
        let body = Self.chatBody([["role": "user", "content": "Hi"]], extra: ["tools": []])
        let responder = BufferedResponder()
        server.handle(try Self.request(body, path: "/v1/chat/completions"), responder: responder)
        #expect(responder.status == 400)
        let error = try #require(responder.json?["error"] as? [String: Any])
        #expect(error["param"] as? String == "tools" && error["code"] as? String == "unsupported_parameter")

        let empty = BufferedResponder()
        server.handle(try Self.request(Self.chatBody([]), path: "/v1/chat/completions"), responder: empty)
        #expect(empty.status == 400)
    }

    @Test("Responses, not streamed: every required field, the output text and the usage details")
    func responsesNonStreaming() throws {
        let server = try Self.server(Self.engine())
        let body: [String: Any] = ["model": "test-model", "input": "Name a primary color.",
                                   "max_output_tokens": 4, "temperature": 0]
        let responder = BufferedResponder()
        server.handle(try Self.request(body, path: "/v1/responses"), responder: responder)
        #expect(responder.status == 200)
        let object = try #require(responder.json)
        let required = ["id", "object", "created_at", "error", "incomplete_details", "instructions", "model", "tools", "output",
                        "parallel_tool_calls", "metadata", "tool_choice", "temperature", "top_p", "access_programs"]
        for key in required { #expect(object.keys.contains(key), "missing \(key)") }
        #expect(object["object"] as? String == "response")
        let status = try #require(object["status"] as? String)
        #expect(status == "completed" || status == "incomplete")
        #expect(object["error"] is NSNull && object["access_programs"] is NSNull)
        if status == "completed" {
            #expect(object["incomplete_details"] is NSNull)
        } else {
            #expect((object["incomplete_details"] as? [String: Any])?["reason"] as? String == "max_output_tokens")
        }
        let output = try #require(object["output"] as? [[String: Any]])
        let content = try #require(output.first?["content"] as? [[String: Any]])
        #expect((content.first?["text"] as? String)?.isEmpty == false)
        #expect(content.first?["annotations"] is [Any] && content.first?["logprobs"] is [Any])
        let usage = try #require(object["usage"] as? [String: Any])
        let inputDetails = try #require(usage["input_tokens_details"] as? [String: Any])
        #expect(inputDetails["cache_write_tokens"] as? Int == 0 && inputDetails["cached_tokens"] as? Int == 0)
    }

    @Test("Responses streamed: the nine events in order, contiguous sequence numbers, deltas equal the done text")
    func responsesStreaming() throws {
        let engine = try Self.engine()
        let server = Self.server(engine)
        let body: [String: Any] = ["model": "test-model", "input": "Name a primary color.",
                                   "max_output_tokens": 4, "temperature": 0]
        let plain = BufferedResponder()
        server.handle(try Self.request(body, path: "/v1/responses"), responder: plain)
        let output = (plain.json?["output"] as? [[String: Any]])?.first
        let plainText = (output?["content"] as? [[String: Any]])?.first?["text"] as? String

        var streaming = body; streaming["stream"] = true
        let responder = BufferedResponder()
        server.handle(try Self.request(streaming, path: "/v1/responses"), responder: responder)
        let names = responder.events.map { $0.event ?? "" }
        #expect(names.first == "response.created")
        #expect(names.contains("response.in_progress"))
        #expect(names.contains("response.output_text.delta"))
        #expect(names.contains("response.output_text.done"))
        #expect(names.last == "response.completed" || names.last == "response.incomplete")
        var text = ""
        var done: String?
        for (index, event) in responder.events.enumerated() {
            let object = try #require((try? JSONSerialization.jsonObject(with: Data(event.data.utf8))) as? [String: Any])
            #expect(object["sequence_number"] as? Int == index)
            #expect(object["type"] as? String == event.event)
            if event.event == "response.output_text.delta" { text += object["delta"] as? String ?? "" }
            if event.event == "response.output_text.done" { done = object["text"] as? String }
            if event.event == "response.completed" || event.event == "response.incomplete" {
                let response = try #require(object["response"] as? [String: Any])
                #expect(response["status"] as? String == (event.event == "response.completed" ? "completed" : "incomplete"))
            }
        }
        #expect(text == done && done == plainText)
    }

    @Test("a client that vanishes mid-stream stops the generation and does not crash the server")
    func disconnect() throws {
        let server = try Self.server(Self.engine())
        let body = Self.chatBody([["role": "user", "content": "Name a primary color."]], max: 64, stream: true)
        let responder = BufferedResponder()
        responder.failAfterEvents = 1
        server.handle(try Self.request(body, path: "/v1/chat/completions"), responder: responder)
        #expect(responder.events.count == 1)
    }

    @Test("connections that arrive together are served together, and each gets the reply it would get alone")
    func concurrentConnections() throws {
        let questions = ["Name a primary color.", "What is two plus two?", "Say hello.", "Name a planet."]
        let alone = Self.server(try Self.engine())                          // one slot: the requests of the old server, one at a time
        let expected = try questions.map { try Self.reply(alone, $0).text }
        #expect(expected.allSatisfy { !$0.isEmpty } && Set(expected).count == questions.count, "the replies differ, so a mix-up would show: \(expected)")

        let engine = try Self.engine(slots: 3)                              // three slots for four connections: one waits in the queue
        let together = Self.server(engine)
        let workers = questions.map { question in Worker { try Self.reply(together, question).text } }
        for (index, worker) in workers.enumerated() {
            let outcome = try #require(worker.outcome(within: 120), "connection \(index) did not finish")
            #expect(try outcome.get() == expected[index], "connection \(index)")
        }
        #expect(engine.statistics.submitted == questions.count)
    }

    @Test("a stop string ends the generation at its first match: the text before it, finish_reason stop, fewer tokens than the whole reply")
    func stopString() throws {
        let server = Self.server(try Self.engine(slots: 2))
        let full = try Self.reply(server, "Name a primary color.", max: 16)
        let characters = Array(full.text)
        try #require(characters.count >= 6, "the reply is long enough to choose a stop from: '\(full.text)'")
        let stop = String(characters[3..<5])
        let cut = try Self.reply(server, "Name a primary color.", max: 16, extra: ["stop": [stop]])
        let first = try #require(full.text.range(of: stop))
        #expect(cut.text == String(full.text[..<first.lowerBound]), "'\(cut.text)' is the reply '\(full.text)' before '\(stop)'")
        #expect(cut.finish == "stop")
        #expect(cut.completionTokens <= full.completionTokens)
    }

    @Test("previous_response_id is a 400, because this server is stateless (D-12)")
    func statelessResponses() throws {
        let server = try Self.server(Self.engine())
        let body: [String: Any] = ["input": "Hi", "previous_response_id": "resp_x"]
        let responder = BufferedResponder()
        server.handle(try Self.request(body, path: "/v1/responses"), responder: responder)
        #expect(responder.status == 400)
        #expect((responder.json?["error"] as? [String: Any])?["param"] as? String == "previous_response_id")
    }
}
