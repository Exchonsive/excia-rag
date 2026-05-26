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
        
        # Mapping label harus sama persis dengan saat training
        self.label_mapping = {0: "Aqidah", 1: "Fiqih/Hukum", 2: "Akhlak/Psikologi", 3: "Kisah/Sejarah", 4: "Muamalah/Sosial"}
        
        print("2. Memuat Model MiniLM & Koneksi Pinecone...")
        self.embed_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = self.pc.Index("excia-index")

    def bersihkan_html(self, raw_html):
        """Menghapus tag HTML (seperti <p>, <a>) agar menjadi teks mentah"""
        soup = BeautifulSoup(raw_html, "html.parser")
        return soup.get_text(strip=True)

    def prediksi_intent(self, teks):
        """Mengklasifikasikan artikel ke dalam 5 kategori"""
        inputs = self.tokenizer(teks, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = self.intent_model(**inputs)
        prediksi_idx = torch.argmax(outputs.logits, dim=1).item()
        return self.label_mapping[prediksi_idx]

    def scrape_dan_upsert(self, rss_url):
        print(f"Menarik artikel terbaru dari {rss_url}...")
        feed = feedparser.parse(rss_url)
        vectors_to_upsert = []

        # Batasi mengambil 3 artikel terbaru setiap kali jalan agar efisien
        for entry in feed.entries[:3]: 
            judul = entry.title
            link = entry.link
            
            # Beberapa RSS menyimpan konten di 'content', ada juga di 'description'
            konten_mentah = entry.content[0].value if 'content' in entry else entry.description
            konten_bersih = self.bersihkan_html(konten_mentah)
            
            teks_lengkap = f"Judul: {judul}. Isi: {konten_bersih}"

            # Eksekusi Pilar 1: IndoBERT
            intent_artikel = self.prediksi_intent(teks_lengkap)
            
            # Eksekusi Pilar 2: MiniLM
            embedding = self.embed_model.encode(teks_lengkap).tolist()

            # Metadata khusus Artikel (Sesuai Blueprint)
            metadata = {
                "tipe_dokumen": "artikel",
                "judul": judul,
                "url": link,
                "teks_lengkap": teks_lengkap,
                "intent_kategori": intent_artikel 
            }

            # Generate ID unik berdasarkan URL artikel
            vec_id = f"artikel_{link.split('/')[-2]}"
            
            vectors_to_upsert.append({
                "id": vec_id,
                "values": embedding,
                "metadata": metadata
            })

        if vectors_to_upsert:
            self.index.upsert(vectors=vectors_to_upsert)
            print(f"Selesai! {len(vectors_to_upsert)} artikel berhasil di-upsert ke Pinecone.")

if __name__ == "__main__":
    # GANTI dengan username Hugging Face milikmu
    updater = ExciaUpdater(hf_repo_name="Exchonsive/excia-indobert-intent")
    
    # Target URL: Menggunakan RSS Konsultasi Syariah (Tanya Jawab Agama)
    updater.scrape_dan_upsert("https://konsultasisyariah.com/feed/")