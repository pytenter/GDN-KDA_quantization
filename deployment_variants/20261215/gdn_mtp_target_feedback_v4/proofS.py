"""Build a single reviewable PDF and check all rendered pages, using the same PNG source data."""
from pathlib import Path
import sys,subprocess,math
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from pypdf import PdfReader
name=sys.argv[1];p=Path('report')/name/'figures';fig=sorted(p.glob('figure-*.png'))
target=Path("output/pdf") if name=='selection' and len(fig)==10 else Path('tmp/pdfs')
target.mkdir(exist_ok=True,parents=True)
out=target/'Utility-v4.pdf'
assert len(fig)==(10 if name=='selection' and 'preview' not in sys.argv else 9)
c=canvas.Canvas(str(out),pagesize=(800,420))
c.setAuthor('GDN-KDA_quantization');c.setTitle('Utility-v4 | Target-feedback calibration for native MTP')
for j,path in enumerate(fig):
    c.setFillColor(colors.HexColor('#102840'));c.rect(0,384,800,36,fill=1,stroke=0)
    c.setFillColor(colors.white);c.setFont('Helvetica-Bold',10)
    c.drawString(32,398,'UTILITY-V4     /     TARGET FEEDBACK FOR NATIVE MTP')
    c.setFont('Helvetica',9)
    c.drawRightString(768,398,'Qwen3.5-9B    /    RTX 4090    /    SPEED-Bench v1.1')
    c.drawImage(str(path),24,30,width=752,height=336,mask='auto')
    c.setFillColor(colors.HexColor('#526A80'));c.setFont('Helvetica',8)
    c.drawString(32,12,'ONLINE   /   UNSEEN PROMPTS' if j==9 else 'OFFLINE   /   TRAINING PROMPTS ONLY')
    c.drawRightString(768,12,f'Source     {path.stem}.csv')
    c.showPage()
c.save();assert len(PdfReader(out).pages)==len(fig)
stage=Path("tmp/pdfs")/name;stage.mkdir(exist_ok=True,parents=True)
subprocess.run(['pdftoppm','-scale-to','1100','-png',str(out),str(stage/'proof')],check=True)
images=sorted(stage.glob('proof*.png'))
assert len(images)==len(fig)
wall=Image.new('RGB',(1300,345*math.ceil(len(fig)/2)),(238,243,246))
for j,f in enumerate(images):
    im=Image.open(f).convert('RGB');im.thumbnail((645,340));wall.paste(im,((j%2)*650,(j//2)*345))
wall.save(stage/'contact.png');print(out,len(fig))

