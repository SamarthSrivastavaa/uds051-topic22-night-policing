"""
make_qr.py - make the QR code for the report cover page.

    python make_qr.py https://github.com/<your-username>/<repo-name>

Writes cover_qr.png. In the Word report, right-click the QR image on the
cover page -> Change Picture -> pick this file.
"""
import sys
import qrcode

url = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/samarthsrivastavaa/uds051-topic22-night-policing"
img = qrcode.make(url, box_size=10, border=2)
img.save("cover_qr.png")
print(f"cover_qr.png written for {url}")
