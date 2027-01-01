# Proposal: Enum-Validated User Preferences Slot After System Prompt

## Problem
End users cannot customize response style (concise/detailed), output language, or preferred format (bullets/table/steps) without risking System Prompt tampering or prompt injection.

## Solution
Add an enum-validated `UserPreferences` model (`style`, `language`, `format`) to `QueryRequest` (`api/chat_routes.py`), pass it through `GenericQueryHandler` into `ReActAgent`, and append a sandboxed `<user_preferences>` block after the read-only core System Prompt (rejecting any non-enum / free-text values with `422`).
