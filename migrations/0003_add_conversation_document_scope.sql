BEGIN;

CREATE TABLE conversation_documents (
    conversation_id INTEGER NOT NULL
        REFERENCES conversations(id) ON DELETE CASCADE,
    document_id INTEGER NOT NULL
        REFERENCES documents(id) ON DELETE CASCADE,
    CONSTRAINT pk_conversation_documents
        PRIMARY KEY (conversation_id, document_id)
);

COMMIT;