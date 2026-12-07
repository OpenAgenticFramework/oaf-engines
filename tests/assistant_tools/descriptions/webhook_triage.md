# Webhook triage

A support form posts every new request to a webhook. Mark a request urgent when its priority is
"high" or its text mentions an outage. Send urgent requests to the on-call route and every other
request to the queue.

## Tests

```json
[
  {
    "input": {"items": [{"text": "Checkout OUTAGE in the EU", "priority": "low"}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"to_oncall.0.route": "oncall", "to_oncall.0.urgent": true}},
      {"type": "matches_schema", "schema": {"type": "object", "not": {"required": ["to_queue"]}}}
    ]
  },
  {
    "input": {"items": [{"text": "Please change my invoice address", "priority": "normal"}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"to_queue.0.route": "queue", "to_queue.0.urgent": false}},
      {"type": "matches_schema", "schema": {"type": "object", "not": {"required": ["to_oncall"]}}}
    ]
  },
  {
    "input": {"items": [{"text": "Refund please", "priority": "high"}, {"text": "Hello", "priority": "low"}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"to_oncall.0.text": "Refund please", "to_queue.0.text": "Hello"}}
    ]
  }
]
```
