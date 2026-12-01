CREATE TABLE article_views (
    article_id TEXT PRIMARY KEY NOT NULL,
    views INTEGER NOT NULL CHECK (views >= 0)
) WITHOUT ROWID;
