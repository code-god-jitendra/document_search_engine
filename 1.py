import os
import re
import requests
from bs4 import BeautifulSoup
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

portal_url = "https://www.imsnsit.org/imsnsit/notifications.php"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": portal_url
}

# 1. Create a directory to store the PDFs
download_dir = "downloads"
os.makedirs(download_dir, exist_ok=True)

session = requests.Session()
session.headers.update(headers)

print("Establishing session and fetching portal...")
response = session.get(portal_url, verify=False)
soup = BeautifulSoup(response.text, 'html.parser')

# Find all links containing the encrypted payload
document_links = soup.find_all('a', href=lambda href: href and 'plum_url.php' in href)
print(f"Found {len(document_links)} documents. Starting download...\n")

# 2. Iterate and download (Limiting to first 5 for testing)
for index, link in enumerate(document_links[:20], start=1):
    raw_url = link['href']
    
    # Format the URL correctly
    if raw_url.startswith('/'):
        full_url = "https://www.imsnsit.org" + raw_url
    elif not raw_url.startswith('http'):
        full_url = "https://www.imsnsit.org/imsnsit/" + raw_url
    else:
        full_url = raw_url

    # Grab the text of the link to use as the filename, sanitize it to remove illegal characters
    raw_title = link.get_text(strip=True) or f"Notice_{index}"
    safe_title = re.sub(r'[\\/*?:"<>|]', "", raw_title)[:100] # Keep it under 100 chars
    
    print(f"[{index}/5] Fetching: {safe_title[:50]}...")
    
    try:
        # Stream the download to handle large PDFs safely
        doc_response = session.get(full_url, verify=False, stream=True, timeout=10)
        content_type = doc_response.headers.get('Content-Type', '').lower()
        
        # Determine the file extension
        ext = ".pdf" if 'pdf' in content_type else ".jpg" if 'jpeg' in content_type else ".unknown"
        
        if ext != ".unknown":
            file_path = os.path.join(download_dir, f"{safe_title}{ext}")
            
            # Write the raw bytes to a local file
            with open(file_path, 'wb') as f:
                for chunk in doc_response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"    -> Saved as {ext}")
        else:
            print(f"    -> Skipped (Unknown format: {content_type})")
            
    except Exception as e:
        print(f"    -> Failed to download: {e}")

print("\nTest batch complete. Check your 'downloads' folder!")