-- Idempotent migration for Dual-Layer ConversationHistory read-model columns
ALTER TABLE conversation_history
    ADD COLUMN IF NOT EXISTS citations JSONB DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS suggested_questions JSONB DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS turn_metadata JSONB DEFAULT '{}'::jsonb;
