import os
import feedparser
from bs4 import BeautifulSoup
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import torch

class ExciaUpdater:
    def __init__(self, hf_repo_name):
        print("1. Memuat Model IndoBERT dari Hugging Face...")
        self.hf_repo = hf_repo_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_repo)
        self.intent_model = AutoModelForSequenceClassification.from_pretrained(self.hf_repo)
        
        self.label_mapping = {0: "Aqidah", 1: "Fiqih/Hukum", 2: "Akhlak/Psikologi", 3: "Kisah/Sejarah", 4: "Muamalah/Sosial"}
        
        print("2. Memuat Model MiniLM & Koneksi Pinecone...")
        self.embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = self.pc.Index("excia-index")

    def bersihkan_html(self, raw_html):
        soup = BeautifulSoup(raw_html, "html.parser")
        return soup.get_text(strip=True)

    def prediksi_intent(self, teks):
        inputs = self.tokenizer(teks, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = self.intent_model(**inputs)
        prediksi_idx = torch.argmax(outputs.logits, dim=1).item()
        return self.label_mapping[prediksi_idx]

    def scrape_dan_upsert_banyak(self, daftar_rss_url):
        total_berhasil = 0
        
        for rss_url in daftar_rss_url:
            print(f"\n[+] Menarik artikel dari: {rss_url}...")
            try:
                feed = feedparser.parse(rss_url)
                vectors_to_upsert = []

                # Ambil 5 artikel terbaru dari masing-masing situs
                for entry in feed.entries[:5]: 
                    judul = entry.title
                    link = entry.link
                    
                    if 'content' in entry:
                        konten_mentah = entry.content[0].value
                    elif 'description' in entry:
                        konten_mentah = entry.description
                    else:
                        continue # Lewati jika tidak ada konten sama sekali
                        
                    konten_bersih = self.bersihkan_html(konten_mentah)
                    teks_lengkap = f"Judul: {judul}. Isi: {konten_bersih}"

                    # Klasifikasi Intent dengan IndoBERT
                    intent_artikel = self.prediksi_intent(teks_lengkap)
                    
                    # Embedding dengan MiniLM
                    embedding = self.embed_model.encode(teks_lengkap).tolist()

                    metadata = {
                        "tipe_dokumen": "artikel",
                        "judul": judul,
                        "url": link,
                        "teks_lengkap": teks_lengkap[:1000], # Batasi metadata agar tidak terlalu berat
                        "intent_kategori": intent_artikel 
                    }

                    vec_id = f"artikel_{link.split('/')[-2] if link.endswith('/') else link.split('/')[-1]}"
                    
                    vectors_to_upsert.append({
                        "id": vec_id,
                        "values": embedding,
                        "metadata": metadata
                    })

                if vectors_to_upsert:
                    self.index.upsert(vectors=vectors_to_upsert)
                    total_berhasil += len(vectors_to_upsert)
                    print(f"    -> Sukses! {len(vectors_to_upsert)} artikel masuk dengan aman.")
            
            except Exception as e:
                print(f"    -> Gagal menarik dari {rss_url}. Error: {e}")

        print(f"\n🎉 SELESAI! Total {total_berhasil} artikel baru dari berbagai sumber berhasil ditambahkan ke Pinecone.")

if __name__ == "__main__":
    updater = ExciaUpdater(hf_repo_name="Exchonsive/excia-indobert-intent")
    
    # LIST SUMBER RSS (Kamu bisa tambahkan lebih banyak lagi nanti)
    daftar_situs = [
        "https://konsultasisyariah.com/feed/",
        "https://muslim.or.id/feed",
        "https://rumaysho.com/feed",
        "https://muhammadiyah.or.id/feed/"
    ]
    
    updater.scrape_dan_upsert_banyak(daftar_situs)
