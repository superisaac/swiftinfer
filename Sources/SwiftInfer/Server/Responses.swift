// POST /v1/responses, stateless (W5 to W7, Appendix C.2; plan M12 and D-12).
//
// The same engine call as Chat Completions, a different wire shape: the Response object has fifteen required fields (explicit
// nulls included), and a stream is nine events with contiguous sequence numbers, not `data: [DONE]`. There is no previous
// response to continue: `previous_response_id` is refused with a 400, as D-12 allows.

import Foundation

public enum Responses {
    public static func handle(
        _ request: HTTPRequest, host: EngineHost, responder: HTTPResponder, defaults: SamplingParams
    ) throws {
        let body = try RequestJSON.object(request.body, endpoint: "responses")
        try ParameterPolicy.checkResponses(body)
        let converted = try MessageConversion.responses(body)
        let maxNewTokens = try ParameterPolicy.maxNewTokens(body, default: host.defaultMaxTokens)
        let sampling = try ParameterPolicy.sampling(body, defaults: defaults)
        let stops = try ParameterPolicy.stop(body)
        let stream = RequestJSON.bool(body, "stream") ?? false
        let responseID = "resp_" + token()
        let messageID = "msg_" + token()
        let createdAt = Int(Date().timeIntervalSince1970)
        var matcher = StopMatcher(stops)
        var emitted = ""
        var sequence = 0

        let instructions: Any = converted.instructions.map { $0 as Any } ?? NSNull()
        let requestedMax: Any = body["max_output_tokens"] != nil ? maxNewTokens : NSNull()
        let metadata = RequestJSON.dictionary(body, "metadata") ?? [:]

        func response(status: String, completedAt: Any?, error: Any?, incomplete: Any?, output: [Any], usage: Any?) -> [String: Any] {
            [
                "id": responseID, "object": "response", "created_at": createdAt, "status": status,
                "completed_at": completedAt ?? NSNull(), "error": error ?? NSNull(),
                "incomplete_details": incomplete ?? NSNull(), "instructions": instructions,
                "max_output_tokens": requestedMax, "model": host.info.modelName, "output": output,
                "parallel_tool_calls": true, "previous_response_id": NSNull(),
                "temperature": sampling.temperature, "top_p": sampling.topP ?? 1,
                "tool_choice": "auto", "tools": [], "metadata": metadata, "usage": usage ?? NSNull(),
                "access_programs": NSNull(),
            ]
        }
        let inProgress = response(status: "in_progress", completedAt: nil, error: nil, incomplete: nil, output: [], usage: nil)

        if stream {
            try responder.beginStream(headers: ["Content-Type": "text/event-stream; charset=utf-8"])
            try responder.sendResponseEvent(type: "response.created", sequence: sequence,
                                            fields: ["response": inProgress]); sequence += 1
            try responder.sendResponseEvent(type: "response.in_progress", sequence: sequence,
                                            fields: ["response": inProgress]); sequence += 1
            let item: [String: Any] = ["id": messageID, "type": "message", "status": "in_progress",
                                       "role": "assistant", "content": []]
            try responder.sendResponseEvent(type: "response.output_item.added", sequence: sequence,
                                            fields: ["output_index": 0, "item": item]); sequence += 1
            let emptyPart: [String: Any] = ["type": "output_text", "text": "", "annotations": [], "logprobs": []]
            try responder.sendResponseEvent(type: "response.content_part.added", sequence: sequence,
                                            fields: ["item_id": messageID, "output_index": 0, "content_index": 0,
                                                     "part": emptyPart]); sequence += 1
        }

        do {
            let result = try host.generate(messages: converted.messages, maxNewTokens: maxNewTokens, sampling: sampling) { piece in
                let (text, stopped) = matcher.append(piece)
                if !text.isEmpty {
                    emitted += text
                    if stream {
                        try responder.sendResponseEvent(type: "response.output_text.delta", sequence: sequence, fields: [
                            "item_id": messageID, "output_index": 0, "content_index": 0, "delta": text, "logprobs": [],
                        ])
                        sequence += 1
                    }
                }
                return !stopped
            }
            let tail = matcher.finish()
            if !tail.isEmpty {
                emitted += tail
                if stream {
                    try responder.sendResponseEvent(type: "response.output_text.delta", sequence: sequence, fields: [
                        "item_id": messageID, "output_index": 0, "content_index": 0, "delta": tail, "logprobs": [],
                    ])
                    sequence += 1
                }
            }
            let stopped = matcher.matched || result.finishReason == .eos
            let status = stopped ? "completed" : (result.finishReason == .length || result.finishReason == .contextFull ? "incomplete" : "completed")
            let incomplete: Any? = status == "incomplete" ? ["reason": "max_output_tokens"] : nil
            let part: [String: Any] = ["type": "output_text", "text": emitted, "annotations": [], "logprobs": []]
            let outputItem: [String: Any] = ["id": messageID, "type": "message", "status": status == "completed" ? "completed" : "incomplete",
                                             "role": "assistant", "content": [part]]
            let usage = usage(result)
            let final = response(status: status, completedAt: Int(Date().timeIntervalSince1970), error: nil,
                                 incomplete: incomplete, output: [outputItem], usage: usage)
            if stream {
                try responder.sendResponseEvent(type: "response.output_text.done", sequence: sequence, fields: [
                    "item_id": messageID, "output_index": 0, "content_index": 0, "text": emitted, "logprobs": [],
                ]); sequence += 1
                try responder.sendResponseEvent(type: "response.content_part.done", sequence: sequence, fields: [
                    "item_id": messageID, "output_index": 0, "content_index": 0, "part": part,
                ]); sequence += 1
                try responder.sendResponseEvent(type: "response.output_item.done", sequence: sequence, fields: [
                    "output_index": 0, "item": outputItem,
                ]); sequence += 1
                try responder.sendResponseEvent(type: status == "completed" ? "response.completed" : "response.incomplete",
                                                sequence: sequence, fields: ["response": final])
                try responder.endStream()
            } else {
                try responder.sendJSON(status: 200, object: final)
            }
        } catch {
            if stream {
                let apiError = (error as? APIError) ?? APIError.internalError("\(error)")
                let errorObject: [String: Any] = ["code": apiError.code ?? "server_error", "message": apiError.message]
                let errorEvent: [String: Any] = [
                    "type": "error", "sequence_number": sequence, "code": apiError.code ?? "server_error",
                    "message": apiError.message, "param": apiError.param.map { $0 as Any } ?? NSNull(),
                ]
                if let data = try? JSONSerialization.data(withJSONObject: errorEvent) {
                    try? responder.sendEvent(event: "error", data: String(decoding: data, as: UTF8.self))
                    sequence += 1
                }
                let failed = response(status: "failed", completedAt: Int(Date().timeIntervalSince1970), error: errorObject,
                                      incomplete: nil, output: [], usage: nil)
                try? responder.sendResponseEvent(type: "response.failed", sequence: sequence, fields: ["response": failed])
                try? responder.endStream()
                return
            }
            throw error
        }
    }

    static func usage(_ result: GenerationResult) -> [String: Any] {
        [
            "input_tokens": result.promptTokens,
            "input_tokens_details": ["cached_tokens": result.cachedTokens, "cache_write_tokens": 0],
            "output_tokens": result.completionTokens,
            "output_tokens_details": ["reasoning_tokens": 0],
            "total_tokens": result.promptTokens + result.completionTokens,
        ]
    }

    static func token() -> String {
        String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(16))
    }
}
