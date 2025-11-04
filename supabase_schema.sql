-- Enable pgvector in your Supabase project first.

create table if not exists documents (
  id uuid primary key default gen_random_uuid(),
  client_id text not null,
  filename text not null,
  mime text,
  text text not null,
  tokens int,
  created_at timestamp default now()
);

-- 1536 dims for text-embedding-3-small
create table if not exists doc_chunks (
  id uuid primary key default gen_random_uuid(),
  doc_id uuid references documents(id) on delete cascade,
  client_id text not null,
  chunk_index int,
  content text not null,
  tokens int,
  embedding vector(1536)
);

create index if not exists doc_chunks_client_idx on doc_chunks (client_id, doc_id, chunk_index);
create index if not exists doc_chunks_embedding_idx on doc_chunks using ivfflat (embedding vector_cosine_ops);

-- Similarity function to fetch top-N chunks for a given client & query embedding
create or replace function match_chunks(p_client_id text, p_query_embedding vector(1536), p_match_count int)
returns table(
  id uuid,
  doc_id uuid,
  content text,
  similarity float
)
language sql stable as $$
  select dc.id, dc.doc_id, dc.content,
         1 - (dc.embedding <=> p_query_embedding) as similarity
  from doc_chunks dc
  where dc.client_id = p_client_id
  order by dc.embedding <=> p_query_embedding
  limit p_match_count
$$;
