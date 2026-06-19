"""Check what config the server is actually using."""
import requests

# Test with a known fake image
print("Testing server configuration...")

# Check if server is running
try:
    response = requests.get("http://127.0.0.1:8000/docs")
    print("Server is running")
except:
    print("Server is NOT running!")
    exit(1)

# Upload and analyze a fake image
import os
fake_image_path = "data/test/fake/easy_103_1111.jpg"

if os.path.exists(fake_image_path):
    # Upload
    with open(fake_image_path, 'rb') as f:
        files = {'file': ('test_fake.jpg', f, 'image/jpeg')}
        upload_resp = requests.post("http://127.0.0.1:8000/api/v1/upload/image", files=files)

    if upload_resp.status_code == 200:
        file_id = upload_resp.json()['file_id']
        print(f"Uploaded: {file_id}")

        # Analyze
        analyze_resp = requests.post(f"http://127.0.0.1:8000/api/v1/analyze/image/{file_id}?generate_heatmap=false")

        if analyze_resp.status_code == 200:
            result = analyze_resp.json()
            print(f"\nAnalysis Result:")
            print(f"  is_deepfake: {result['is_deepfake']}")
            print(f"  cnn_score: {result['cnn_score']:.4f}")
            print(f"  confidence: {result['confidence']:.4f}")

            if result['cnn_score'] > 0.5:
                print("\n✓ Model is working correctly (detected fake)")
            else:
                print("\n✗ Model is NOT working (should detect fake)")
                print("  → Server needs to be FULLY restarted (Ctrl+C then restart)")
        else:
            print(f"Analysis failed: {analyze_resp.status_code}")
    else:
        print(f"Upload failed: {upload_resp.status_code}")
else:
    print(f"Test image not found: {fake_image_path}")
