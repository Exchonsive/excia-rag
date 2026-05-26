# excia-rag

## Ringkasan

`excia-rag` adalah scraper RSS sederhana yang mengambil artikel terbaru dari feed,  mengklasifikasikan konten dengan model IndoBERT, membuat embedding teks menggunakan `sentence-transformers`, dan mengunggah vektor serta metadata ke Pinecone.

## Fitur

- Ambil artikel dari RSS feed
- Bersihkan konten HTML menggunakan BeautifulSoup
- Klasifikasikan artikel ke dalam kategori agama menggunakan model Hugging Face IndoBERT
- Buat embedding teks multibahasa dengan `paraphrase-multilingual-MiniLM-L12-v2`
- Upsert vektor ke Pinecone untuk pencarian dan retrieval berbasis embedding

## Persyaratan

- Python 3.8+
- `feedparser`
- `beautifulsoup4`
- `transformers`
- `sentence-transformers`
- `torch`
- `pinecone-client`
