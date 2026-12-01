import requests
import io
from PIL import Image, ImageDraw

categories = [
    'carpet', 'grid', 'leather', 'tile', 'wood',
    'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut',
    'pill', 'screw', 'toothbrush', 'transistor', 'zipper'
]

# Create sample defective image
img = Image.new('RGB', (256, 256), color=(150, 150, 150))
draw = ImageDraw.Draw(img)
draw.ellipse([(80, 80), (170, 170)], fill=(30, 30, 30))
buf = io.BytesIO()
img.save(buf, format='PNG')
img_bytes = buf.getvalue()

print('=== TESTING ALL 15 CATEGORIES ON LIVE FASTAPI BACKEND ===', flush=True)
for cat in categories:
    files = {'file': (f'{cat}_test.png', img_bytes, 'image/png')}
    r = requests.post(f'http://127.0.0.1:8000/api/inspect/patchcore/{cat}', files=files)
    assert r.status_code == 200, f'Failed for {cat}: {r.text}'
    d = r.json()
    assert d['category'] == cat
    assert d['model_type'] == 'patchcore'
    assert 'anomaly_score' in d
    assert 'threshold' in d
    assert 'heatmap_base64' in d and len(d['heatmap_base64']) > 500
    assert 'overlay_base64' in d and len(d['overlay_base64']) > 500
    score = d['anomaly_score']
    thresh = d['threshold']
    pred = d['prediction']
    hm_len = len(d['heatmap_base64'])
    ov_len = len(d['overlay_base64'])
    print(f'  {cat:12s} | Score: {score:6.2f} | Thresh: {thresh:5.2f} | Pred: {pred:9s} | Heatmap: {hm_len}B | Overlay: {ov_len}B', flush=True)

print('\n=== TESTING ERROR CASES ON LIVE BACKEND ===', flush=True)
# 1. Invalid category
r1 = requests.post('http://127.0.0.1:8000/api/inspect/patchcore/invalid_cat', files={'file': ('a.png', img_bytes, 'image/png')})
print('1. Invalid category status:', r1.status_code, r1.json()['detail'], flush=True)
assert r1.status_code == 400

# 2. Invalid model type
r2 = requests.post('http://127.0.0.1:8000/api/inspect/bad_model/bottle', files={'file': ('a.png', img_bytes, 'image/png')})
print('2. Invalid model status:', r2.status_code, r2.json()['detail'], flush=True)
assert r2.status_code == 400

# 3. Pending Autoencoder (weights missing)
r3 = requests.post('http://127.0.0.1:8000/api/inspect/autoencoder/bottle', files={'file': ('a.png', img_bytes, 'image/png')})
print('3. Autoencoder pending status:', r3.status_code, r3.json()['detail'][:60] + '...', flush=True)
assert r3.status_code == 404

# 4. Non-image file upload
r4 = requests.post('http://127.0.0.1:8000/api/inspect/patchcore/bottle', files={'file': ('notes.txt', b'Hello world', 'text/plain')})
print('4. Non-image upload status:', r4.status_code, r4.json()['detail'], flush=True)
assert r4.status_code == 400

print('\nALL 15 CATEGORY INFERENCES AND ERROR TESTS PASSED ON LIVE FASTAPI SERVER!', flush=True)
