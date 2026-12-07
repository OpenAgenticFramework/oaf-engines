# Form intake

When someone submits the contact form with a name, an email and a message, tidy the name and the
email (no spaces around them, the email in lower case), drop any submission whose email has no "@",
and keep a record of each one with the name, the email and the subject "Contact from" and the name.

## Tests

```json
[
  {
    "input": {"items": [{"name": "  Ana ", "email": " Ana@Example.COM ", "message": "Hi"}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"record.0.name": "Ana", "record.0.email": "ana@example.com", "record.0.subject": "Contact from Ana"}},
      {"type": "matches_schema", "schema": {"type": "object", "properties": {"record": {"type": "array", "items": {"type": "object", "required": ["name", "email", "subject"], "properties": {"name": {}, "email": {}, "subject": {}}, "additionalProperties": false}}}}}
    ]
  },
  {
    "input": {"items": [{"name": "Bo", "email": "bo.example.com", "message": "x"}, {"name": "Cy", "email": "CY@x.org", "message": "y"}]},
    "assertions": [
      {"type": "exact_fields", "fields": {"record.0.name": "Cy", "record.0.email": "cy@x.org"}},
      {"type": "matches_schema", "schema": {"type": "object", "properties": {"record": {"type": "array", "maxItems": 1}}}}
    ]
  }
]
```
