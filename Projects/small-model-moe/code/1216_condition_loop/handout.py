"""Scale the handout to A3 and check vector content."""
import sys
from pathlib import Path
import pymupdf as pdf
root,tmp=map(Path,sys.argv[1:])
with pdf.open(tmp/'raw.pdf') as f:
    assert len(f)==1
    with pdf.open() as out:
        sheet=out.new_page(width=297/25.4*72,height=420/25.4*72)
        sheet.show_pdf_page(sheet.rect,f,0)
        out.set_metadata(dict(title='公共计算与少见组合 · 组会讲义'))
        out.save(root/'brief.pdf',garbage=4,deflate=True)
with pdf.open(root/'brief.pdf') as f:
    pg=f[0];s=pg.get_text()
    assert len(pg.get_drawings())>150 and len(pg.get_images())==0 and len(pg.get_fonts())>=2
    assert all(x in s for x in ['H44','H61','85.39%','0.0165','7,056'])
    assert '�' not in s
    pg.get_pixmap(matrix=pdf.Matrix(1.12,1.12)).save(tmp/'proof.png')
    print('Verified A3 vector PDF with',len(s),'characters')
