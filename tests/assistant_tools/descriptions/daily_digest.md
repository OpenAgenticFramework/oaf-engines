# Daily digest

Every morning at 08:00, Madrid time, take the day's articles. Keep the ones scored 5 or more, put
the best first, and write one line that names the best article and says how many are worth reading.

## Tests

```json
[
  {
    "input": {"items": [{"title": "A", "score": 3}, {"title": "B", "score": 9}, {"title": "C", "score": 6}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"by_score.0.title": "B", "by_score.1.title": "C"}},
      {"type": "exact_fields", "fields": {"summary.0.line": "Top today: B (2 worth reading)"}}
    ]
  },
  {
    "input": {"items": [{"title": "Only one", "score": 5}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"summary.0.line": "Top today: Only one (1 worth reading)"}}
    ]
  },
  {
    "input": {"items": [{"title": "Weak", "score": 1}]},
    "assertions": [
      {"type": "matches_schema", "schema": {"type": "object", "required": ["start"], "not": {"required": ["summary"]}}}
    ]
  }
]
```
