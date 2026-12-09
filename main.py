import os
import io
import time
import traceback
from enum import Enum
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from PIL import Image
import edge_tts

app = FastAPI(title="Mesin Diagnosis Kognitif SD")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY belum diatur di server.")
    return genai.Client(api_key=api_key)

class KategoriHambatan(str, Enum):
    VOCAB = "VOCAB"
    ABSTRACT = "ABSTRACT"
    LOGIC = "LOGIC"
    CHAIN = "CHAIN"
    SCALE = "SCALE"
    SYMBOL = "SYMBOL"

class Hambatan(BaseModel):
    teks: str = Field(description="Potongan teks atau soal persis dari buku yang memutus pemahaman.")
    kategori: KategoriHambatan = Field(description="Klasifikasi wajib sesuai 6 enum baku.")
    tingkat: int = Field(ge=1, le=5, description="Skala kesulitan 1 sampai 5.")
    alasan: str = Field(description="Mengapa teks ini memutus pemahaman anak kelas tersebut.")
    prasyarat_hilang: str = Field(description="Konsep dasar apa yang belum diketahui anak sehingga ia macet.")
    jembatan: str = Field(description="Penjelasan singkat membumi tanpa menggurui.")
    contoh_konkret: str = Field(description="Perumpamaan benda/kejadian sehari-hari di Indonesia.")
    langkah_dan_jawaban: str = Field(description="Jika teks berupa soal/hitungan/pertanyaan, tuliskan langkah pengerjaan bertahap beserta jawaban akhirnya. Jika hanya teks bacaan biasa, tuliskan kesimpulan praktis dari kalimat tersebut.")

class HasilDiagnosis(BaseModel):
    kelas_sd: int
    daftar_hambatan: List[Hambatan]

SYSTEM_INSTRUCTION = """
Kamu adalah Mesin Diagnosis Kognitif Pendidikan Dasar (SD). Tugas utamamu adalah membedah titik putus pemahaman anak SD, membangun jembatan pemahaman lokal Indonesia, dan menyediakan langkah penyelesaian beserta jawabannya sebagai bahan pencocokan.

PRINSIP KERJA:
1. Jangan merangkum isi bab. Langsung bedah bagian teks atau soal yang bermasalah.
2. Sesuaikan dengan Tahap Kognitif Jean Piaget (Kelas 1-3 Operasional Konkret Awal, Kelas 4-6 Operasional Konkret Lanjut).
3. Konteks Budaya Lokal Indonesia: Gunakan perumpamaan (jembatan dan contoh_konkret) dari benda, makanan, permainan, atau kejadian sehari-hari di Indonesia.
4. Pada kolom 'langkah_dan_jawaban': Jika potongan teks tersebut merupakan soal hitungan atau pertanyaan latihan, uraikan langkah-langkah mengerjakannya secara runtut dan berikan jawaban akhir yang tepat.

ATURAN KLASIFIKASI (WAJIB PILIH SALAH SATU KODE ENUM):
- VOCAB: Kata serapan, istilah teknis, atau bahasa baku.
- ABSTRACT: Gagasan tanpa wujud fisik langsung.
- LOGIC: Lompatan logika antarparagraf atau urutan operasi.
- CHAIN: Sebab akibat pada kalimat pasif/terbalik.
- SCALE: Angka terlalu besar/kecil, jarak jauh, atau rentang waktu.
- SYMBOL: Tanda baca matematis, rumus, singkatan satuan, atau diagram.
"""

@app.get("/")
def cek_server():
    return {"status": "Server Detektif Halaman Buku aktif!"}

@app.post("/api/diagnosis", response_model=HasilDiagnosis)
async def diagnosis_halaman_buku(
    kelas_sd: int = Form(..., ge=1, le=6),
    foto_halaman: UploadFile = File(...)
):
    try:
        client = get_gemini_client()
        image_bytes = await foto_halaman.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        prompt_user = f"Pindai gambar halaman buku pelajaran ini untuk siswa Kelas {kelas_sd} SD. Ekstrak bagian teks atau soal yang memutus pemahaman, bangun jembatan pemahamannya, dan sertakan langkah penyelesaian beserta jawabannya."

        daftar_model = ["gemini-2.5-flash", "gemini-2.5-pro"]
        last_error = None

        for nama_model in daftar_model:
            for percobaan in range(2):
                try:
                    response = client.models.generate_content(
                        model=nama_model,
                        contents=[image, prompt_user],
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION,
                            response_mime_type="application/json",
                            response_schema=HasilDiagnosis,
                            temperature=0.2,
                        ),
                    )
                    return HasilDiagnosis.model_validate_json(response.text)
                except Exception as err:
                    last_error = err
                    time.sleep(1.5)

        raise last_error

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

class PertanyaanAnak(BaseModel):
    pertanyaan: str
    konteks: str = ""

@app.post("/api/tanya")
async def tanya_detektif(data: PertanyaanAnak):
    try:
        klien = get_gemini_client()
        prompt = f"Kamu Kak Detektif untuk anak SD. Konteks pelajaran: {data.konteks}\nPertanyaan anak: {data.pertanyaan}\nJawab singkat, ceria, dan mudah dipahami anak SD maksimal 3 kalimat tanpa simbol markdown."
        res = klien.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return {"jawaban": res.text.strip()}
    except Exception as e:
        return {"jawaban": f"Wah, Kak Detektif sempat tersandung kabel: {str(e)}"}

class TeksSuara(BaseModel):
    teks: str

@app.post("/api/suara")
async def buat_suara_anak(data: TeksSuara):
    komunikasi = edge_tts.Communicate(
        text=data.teks,
        voice="id-ID-GadisNeural",
        pitch="+28Hz",
        rate="+5%"
    )
    audio_bytes = b""
    async for chunk in komunikasi.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return Response(content=audio_bytes, media_type="audio/mpeg")

class PertanyaanBebas(BaseModel):
    pertanyaan: str
    kelas: str = "4"

@app.post("/api/tanya-bebas")
async def jawab_tanya_bebas(data: PertanyaanBebas):
    try:
        c = get_gemini_client()
        prompt_bebas = f"Kamu adalah Kak Detektif, asisten belajar ceria untuk anak SD kelas {data.kelas}. Jawab pertanyaan ini dengan bahasa sederhana, ramah, jelas, dan tanpa tanda bintang (**). Jika ada salah ketik ringan tetap pahami maksudnya. Jika ada bilangan negatif, selalu tulis kata 'minus' di samping angkanya. Pertanyaan: {data.pertanyaan}"
        res = c.models.generate_content(model="gemini-2.5-flash", contents=prompt_bebas)
        return {"jawaban": res.text}
    except Exception as e:
        return {"jawaban": f"Ups, coba klik sekali lagi ya! ({str(e)})"}
        