import requests
from io import BytesIO
from urllib.parse import urlparse

API_URL = "http://127.0.0.1:8000/api/v1/predict"

# 1) İlk tercih: Wikimedia (UA ister)
PRIMARY_URL = "https://upload.wikimedia.org/wikipedia/commons/1/18/Black_footed_albatross1.jpg"

# 2) Yedekler (genelde 200 döner)
FALLBACK_URLS = [
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg",
    "https://raw.githubusercontent.com/scikit-image/scikit-image/main/skimage/data/astronaut.png",
]

HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_image(url):
    r = requests.get(url, headers=HEADERS, timeout=15)
    print(f"Download from {url} ->", r.status_code, r.headers.get("Content-Type"))
    if r.status_code == 200 and r.headers.get("Content-Type","").startswith("image/"):
        return r.content, r.headers.get("Content-Type")
    return None, None

content, ctype = fetch_image(PRIMARY_URL)
if content is None:
    for u in FALLBACK_URLS:
        content, ctype = fetch_image(u)
        if content is not None:
            break

if content is None:
    raise SystemExit("Hiçbir URL resim döndürmedi. Başka bir link dene veya yerel dosya kullan.")

img_bytes = BytesIO(content)
filename = "image." + (ctype.split("/")[-1] if ctype and "/" in ctype else "jpg")

files = {"image": (filename, img_bytes, ctype or "image/jpeg")}
resp = requests.post(API_URL, files=files, timeout=60)
print("Status Code:", resp.status_code)
print("Response Body:", resp.text)
