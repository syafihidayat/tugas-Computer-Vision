import os
import re
import base64
from openai import OpenAI
import pandas as pd
from jiwer import cer

# =====================================
# Koneksi ke LM Studio (server lokal)
# =====================================
lm_client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"
)

# =====================================
# Lokasi dataset
# =====================================
DATASET_ROOT = "Indonesian License Plate Recognition Dataset"
DIR_IMAGES = os.path.join(DATASET_ROOT, "images", "test")
DIR_LABELS = os.path.join(DATASET_ROOT, "labels", "test")

VALID_EXT = (".jpg", ".jpeg", ".png")

# =====================================
# Daftar kelas karakter (sesuai urutan label YOLO)
# =====================================
CHAR_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

PLATE_PATTERN = re.compile(r'[A-Z]{1,3}[0-9]{1,4}[A-Z]{1,4}')
NON_ALNUM = re.compile(r'[^A-Z0-9]')

PROMPT_TEXT = """
You are a strict OCR engine for Indonesian vehicle plates.

Read the plate in the image carefully.

Return ONLY the plate number in uppercase letters and digits.
Do not include explanations, labels, punctuation, or surrounding words.
If uncertain, return the closest valid plate.

Correct examples:

B9140BCD
BG1352AE
B2634UZF
B9062VEH

Wrong examples:

The license plate is B9062VEH
Plate number: B9062VEH
I can see B9062VEH

Return only:
B9062VEH
"""


def normalize_prediction(raw_text: str) -> str:
    """Bersihkan output model jadi hanya karakter plat yang valid."""
    upper_text = raw_text.upper()

    # Prioritaskan teks yang ada di dalam tanda kutip, kalau ada
    quoted_parts = re.findall(r'"([^"]+)"', upper_text)
    if quoted_parts:
        return NON_ALNUM.sub('', quoted_parts[0])

    stripped = NON_ALNUM.sub('', upper_text)

    candidates = PLATE_PATTERN.findall(stripped)
    if candidates:
        # ambil kandidat terpanjang sebagai hasil terbaik
        return sorted(candidates, key=len, reverse=True)[0]

    return stripped


def load_ground_truth(label_file: str) -> str:
    """Baca label YOLO OCR lalu urutkan karakter berdasarkan posisi x."""
    entries = []

    with open(label_file, "r", encoding="utf-8") as fh:
        for row in fh:
            cols = row.strip().split()
            if len(cols) < 5:
                continue
            cls_idx = int(cols[0])
            x_pos = float(cols[1])
            entries.append((x_pos, CHAR_CLASSES[cls_idx]))

    entries.sort(key=lambda item: item[0])
    return ''.join(ch for _, ch in entries)


def encode_image_base64(path: str) -> str:
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


def run_ocr_on_image(image_b64: str) -> str:
    completion = lm_client.chat.completions.create(
        model="llava-llama-3-8b-v1_1",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_TEXT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    }
                ]
            }
        ],
        temperature=0.1,
        top_p=0.2,
        max_tokens=20
    )
    return completion.choices[0].message.content


def main():
    all_results = []

    image_files = sorted(
        f for f in os.listdir(DIR_IMAGES)
        if f.lower().endswith(VALID_EXT)
    )

    for img_name in image_files:
        img_path = os.path.join(DIR_IMAGES, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(DIR_LABELS, label_name)

        if not os.path.exists(label_path):
            continue

        ground_truth = load_ground_truth(label_path)
        b64_img = encode_image_base64(img_path)

        raw_output = None
        try:
            raw_output = run_ocr_on_image(b64_img)
            prediction = normalize_prediction(raw_output)
        except Exception as err:
            prediction = "ERROR"
            print(f"[GAGAL] {img_name}: {err}")

        score = cer(ground_truth, prediction)

        all_results.append({
            "image": img_name,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "CER_score": round(score, 4)
        })

        print(f"{img_name} | GT: {ground_truth} | Pred: {prediction} "
              f"| CER: {round(score, 4)} | RAW: {raw_output}")

    df_results = pd.DataFrame(all_results)
    df_results.to_csv("ocr_results.csv", index=False)

    print("\n================================")
    print("Total Gambar :", len(df_results))
    print("Rata-rata CER:", round(df_results["CER_score"].mean(), 4))
    print("================================")


if __name__ == "__main__":
    main()
