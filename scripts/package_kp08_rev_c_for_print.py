"""Package unchanged approved Rev C geometry and a proposed print orientation."""
from pathlib import Path
import csv,hashlib,json,math,shutil,struct,collections,zipfile
import cadquery as cq
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader,PdfWriter

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/sensor_mount_kp08/rev_C'
OUT=ROOT/'outputs/sensor_mount_kp08/PRINT_PACKAGE_RevC'
REF=OUT/'REFERENCE_DO_NOT_PRINT'
REF.mkdir(parents=True,exist_ok=True)

source_stl=SRC/'ADXL345_KP08_saddle_rev_C.stl'
assert hashlib.sha256(source_stl.read_bytes()).hexdigest()=='8928649b718a239cfb981744950c037fdf2fb8673a5ae07a6848642fbe85f964'
source=cq.importers.importStep(str(SRC/'ADXL345_KP08_saddle_rev_C.step')).val()
# Original left planar side (X=-11.4) faces the bed; original screw axes Z become horizontal.
side=source.rotate((0,0,0),(0,1,0),-90)
b=side.BoundingBox()
side=side.translate((-b.xmin,-b.ymin,-b.zmin))
assert side.isValid() and len(side.Solids())==1
assert abs(side.Volume()-source.Volume())<1e-6
cq.exporters.export(side,str(OUT/'01_PRINT_THIS_RevC_side_down_mm.stl'),tolerance=.02,angularTolerance=.1)
shutil.copy2(SRC/'ADXL345_KP08_saddle_rev_C.step',OUT/'02_CAD_RevC_original_mm.step')
shutil.copy2(SRC/'assembly_instructions/ASSEMBLY_INSTRUCTIONS_rev_C.pdf',REF/'ASSEMBLY_original_RevC.pdf')
shutil.copy2(SRC/'parameters.json',REF/'parameters.json')
shutil.copy2(SRC/'geometry_validation.json',REF/'geometry_validation.json')
shutil.copy2(SRC/'README_VI.md',REF/'DESIGN_NOTES_RevC.md')
shutil.copy2(ROOT/'outputs/sensor_mount_kp08/rev_A/README_VI.md',REF/'CAD_SOURCE_COMPARISON.md')

# Reuse exact CAD rendering helpers, without rerunning the earlier assembly scripts.
helper=(ROOT/'scripts/render_kp08_assembly_instructions_rev_C.py').read_text(encoding='utf-8').split('# Grey reference ring')[0]
helper=helper.replace("OUT=BASE/'assembly_instructions'","OUT=ROOT/'outputs/sensor_mount_kp08/PRINT_PACKAGE_RevC/REFERENCE_DO_NOT_PRINT'")
ns={"__file__":str(ROOT/'scripts/render_kp08_assembly_instructions_rev_C.py')}
exec(compile(helper,'render_helpers','exec'),ns)
bed=cq.Workplane('XY').box(30,27,.5,centered=(True,True,False)).translate((6,8,-.5)).val()
ns['render']('print_orientation.png',[(bed,(.84,.89,.93)),(side,ns['ORANGE'])],(45,-55,45),(6,8,11),17,size=(1200,850))
ns['render']('saddle_detail.png',[(source,ns['ORANGE'])],(40,-65,60),(0,-1,30),15,size=(1200,850))

BOM=[
 ['Vít giữ bo','M2,5 × 8; bước ren 0,45; đầu tròn/pan chữ thập, thép hoặc inox','2 / bo','4 chiếc cho 1 bo (gồm dự phòng)','Dài 8 mm tính từ dưới đầu; không dùng vít chìm hoặc vít tự khoan'],
 ['Đai ốc thường','M2,5; bước 0,45; lục giác AF5 mm; dày 2 mm; DIN 934','2 / đế','2 × số đế + 2 dự phòng','Không dùng đai ốc khóa nylon, đai ốc bích hoặc loại cao hơn hốc 2,2 mm'],
 ['Long đền phẳng cách điện','Nylon/PA cứng; lỗ 2,7 mm; ngoài 6 mm; dày 0,5 mm','2 / bo','4 chiếc cho 1 bo (gồm dự phòng)','Nằm dưới đầu vít, trên mặt trống; không dùng long đền vênh/cao su/mút'],
]
with (OUT/'04_SHOPPING_LIST.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['Hạng mục','Quy cách','Số lượng lắp','Đề nghị mua','Lưu ý']);w.writerows(BOM)

GUIDE='''BỘ GỬI IN 3D - ĐẾ SENSOR KP08 REV C

File để in: 01_PRINT_THIS_RevC_side_down_mm.stl. Đơn vị mm, tỷ lệ 100%. In 01 đế cho mỗi gối KP08; xin báo giá 1 chiếc và 3 chiếc để chọn theo số gối thực tế. Thư mục REFERENCE_DO_NOT_PRINT chỉ để xem, không in gối/bo/vít/đai ốc.

Hình học Rev C đã được người dùng chấp nhận. STL được xoay đặt cạnh phẳng trái của đế xuống bàn; đây chỉ là phép xoay/tịnh tiến, không sửa hình học. File STEP giữ hệ tọa độ lắp gốc, khác hướng STL. Không tự scale, khoét rộng hốc, tăng đường kính cổ hay thiết kế lại phần đế.

VẬT LIỆU VÀ THÔNG SỐ ĐỀ XUẤT
- PETG không pha sợi, nhựa cứng, filament khô. Dùng profile đã hiệu chỉnh của bên in; không dùng TPU hoặc resin giòn thông thường thay thế tự động. Nếu nhiệt độ vỏ gối thực vượt khả năng vật liệu/keo, phải đánh giá lại trước sử dụng.
- Ưu tiên nozzle 0,25 mm; lớp 0,12-0,16 mm. Nozzle 0,4 chỉ dùng khi preview thể hiện cổ thành 0,8 mm liên tục với ít nhất hai đường vách, không bỏ nét hoặc tạo một đường đơn yếu. Dùng bộ tạo vách bề rộng biến đổi nếu có.
- Chi tiết nhỏ: đề xuất infill 100%, 4 perimeter ở vùng đủ rộng; cổ kê là vành đặc theo số đường slicer thực cho phép, không ép 4 đường vào thành 0,8 mm. Dùng tốc độ chi tiết nhỏ/cooling và nhiệt độ theo profile PETG đã hiệu chỉnh.
- In mặt phẳng bên trái xuống bàn, trục hai lỗ vít nằm ngang. Cách này ưu tiên thớ in dọc cổ kê thay vì xuyên lớp. Dùng brim ngoài khoảng 4-6 mm nếu cần chống lật; không dùng raft nếu không cần.
- Preview support trước in. Chỉ dùng support cục bộ có thể lấy ra, ưu tiên từ bàn in. Không nhồi support trong lỗ Ø2,7, khe đai ốc 5,3 × 2,2, hoặc tì lên vành kê Ø4,3. Nếu có vùng bắt buộc cần support ở các mặt chức năng, báo lại vị trí trước in; không âm thầm in chi tiết lỗi. Không cam kết hướng này hoàn toàn không cần support.
- Giữ sạch cung lõm R14,2 và các mặt tì PCB; bỏ brim/ba via nhẹ không làm đổi kích thước. Không khoan lại lỗ, mài nhỏ cổ hoặc sơn/phủ các mặt chức năng. Bù co lỗ/elephant-foot trong slicer nếu cần, không scale toàn chi tiết.

KÍCH THƯỚC CẦN GIỮ
- Khoảng tâm hai lỗ 15 mm; lỗ vít danh nghĩa Ø2,7.
- Cổ kê ngoài Ø4,3, thành danh nghĩa 0,8. Đường kính ngoài hoàn thiện không vượt Ø4,4 (giới hạn vành tì 0,7 từ mép lỗ bo Ø3). Không tự tăng cổ lên Ø5.
- Đai ốc AF5, dày 2 phải trượt vào hốc AF5,3 cao 2,2 không cần ép; dùng đai ốc thật để thử khi có.
- Hai mặt đỡ PCB đồng phẳng, khoảng cách từ mặt PCB tới vai rộng đủ tránh linh kiện nhô 1,9; khoảng hở thiết kế tối thiểu 0,6.
- Kiểm tra lỗ bằng vít M2,5 thông nhẹ, không tự cắt ren trong nhựa. Yêu cầu dung sai tại các mặt chức năng theo khả năng máy; bên in báo trước nếu không giữ được giới hạn trên. Không áp một dung sai chung +/-0,2 rồi làm cổ vượt giới hạn.

VẬT TƯ MUA
1) 2 vít M2,5 × 8, ren thô bước 0,45, đầu tròn chữ thập (nên mua 4).
2) 2 đai ốc M2,5 AF5 dày 2 mm / mỗi đế; mua thêm 2 dự phòng cho cả bộ.
3) 2 long đền nylon phẳng 2,7 × 6 × 0,5 mm / bo (nên mua 4).
Long đền Ø6 nằm ở mặt trống phía trên; có thể nhô khoảng 0,5 mm khỏi cạnh bo vì tâm lỗ cách cạnh 2,5. Phải kiểm tra không cấn giắc. Vùng tì giới hạn 0,7 mm áp dụng mặt linh kiện phía dưới, không dùng long đền Ø6 làm chân kê dưới bo.
Không cộng thêm long đền kim loại/vênh vào chồng lắp. Không thay vít dài 10 mm khi chưa kiểm tra. Chưa chốt keo trong bộ này: cần loại lớp dán mỏng, cứng, tương thích PETG và vỏ gối; không dùng keo nến/mút để bù khe lớn.

LẮP VÀ KIỂM TRA
Đưa hai đai ốc vào khe từ cạnh, đặt bo mặt linh kiện xuống, đặt long đền trên mặt trống, vặn hai vít nhẹ đều. Thử trên đế trước khi dán lên gối. Không có mô-men siết được xác nhận; không siết đến mức cong PCB hoặc nứt cổ.
Khi thay gối: ngắt nguồn/rút giắc, tháo hai vít và đệm, nhấc bo; đế đã dán ở lại trên gối. Đai ốc có thể tuột khi tháo vít, giữ lại.
Kiểm tra đế trên gối thật không bập bênh, không cấn vòng trong/phớt/vít hãm. CAD KP08 tham khảo chưa trùng hoàn toàn gối thật, không bảo đảm độ ôm lần in đầu. Không ép đế hoặc lấp khe lớn bằng keo. Chưa kiểm chứng độ bền hoặc đáp ứng rung, chưa xác nhận phân loại model trên rig.

NGUỒN ĐỐI CHIẾU
PETG: https://help.prusa3d.com/article/petg_2059
Hướng in, thớ lớp, vách và support: https://help.prusa3d.com/article/modeling-with-3d-printing-in-mind_164135
Đai ốc đúng AF5/t2/bước0,45: https://mecsu.vn/tan-inox-304-din934-m25/i/67320
Long đền nylon 2,7 × 6 × 0,5: https://www.vital-parts.co.uk/nylon-washers/36309-wa125-m25-ny-n
'''
(OUT/'00_READ_FIRST_VI.txt').write_text(GUIDE,encoding='utf-8-sig')
(OUT/'MESSAGE_TO_PRINTER.txt').write_text('''Nhờ bên bạn báo giá in đế sensor KP08 Rev C, số lượng 1 chiếc và 3 chiếc. Dùng file 01_PRINT_THIS_RevC_side_down_mm.stl, đơn vị mm, scale 100%; các file trong REFERENCE_DO_NOT_PRINT chỉ để xem. Đề xuất PETG không pha sợi, nozzle 0,25, lớp 0,12-0,16, infill 100%. STL đã đặt mặt bên xuống bàn, cổ kê nằm ngang. Nhờ xem hướng in và support theo hướng dẫn PDF; giữ đúng cổ Ø4,3/lỗ Ø2,7, khoảng tâm 15 và khe đai ốc AF5,3 × 2,2. Không tự tăng cổ quá Ø4,4 hoặc đổi hình học. Báo trước nếu máy không giữ được chi tiết này hoặc phải đặt support trong lỗ/khe. Giao chi tiết sạch ba via, không khoan/mài lại.\n''',encoding='utf-8-sig')

pdfmetrics.registerFont(TTFont('ArialVI','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialVIB','C:/Windows/Fonts/arialbd.ttf'))
W,H=A4
pdf=OUT/'03_PRINT_AND_HARDWARE_GUIDE_VI.pdf'
c=canvas.Canvas(str(pdf),pagesize=A4)
c.setTitle('KP08 ADXL345 Rev C - Bộ gửi in 3D và vật tư')
def text(s,x,y,size=10,bold=False):
    c.setFont('ArialVIB' if bold else 'ArialVI',size);c.setFillColor(HexColor('#183248'));c.drawString(x,y,s)
def wrap(s,width,size=10):
    words=s.split();lines=[];row=''
    for word in words:
        test=(row+' '+word).strip()
        if pdfmetrics.stringWidth(test,'ArialVI',size)>width and row:lines.append(row);row=word
        else:row=test
    if row:lines.append(row)
    return lines
def paragraph(s,y,size=10,leading=14):
    for line in wrap(s,W-84,size):text(line,42,y,size);y-=leading
    return y-5
def title(n,name):
    text('KP08 / ADXL345 - REV C',42,H-42,17,True)
    text(name,42,H-66,12,True)
    text(f'{n} / 4',W-72,24,9)
    c.setStrokeColor(HexColor('#7292a7'));c.line(42,H-78,W-42,H-78)

title(1,'Yêu cầu gửi bên in')
y=H-103
for s in [
 'Chỉ in 01_PRINT_THIS_RevC_side_down_mm.stl. Đơn vị mm, tỷ lệ 100%. Một đế cho mỗi gối. Xin báo giá 1 và 3 chiếc; số lượng cuối theo số gối thử.',
 'Vật liệu đề xuất: PETG không pha sợi, filament khô, in đặc 100%. Ưu tiên nozzle 0,25 mm, lớp 0,12-0,16 mm. Nhiệt độ/tốc độ dùng profile đã hiệu chỉnh của bên in.',
 'Nozzle 0,4 mm chỉ dùng khi preview tạo cổ thành 0,8 mm liên tục, ít nhất hai đường vách; không dùng một đường đơn yếu. 4 perimeter ở vùng đủ rộng, không ép 4 đường vào cổ.',
 'Hướng in đề xuất: mặt phẳng bên trái đế xuống bàn; hai trục lỗ vít nằm ngang. STL đã xoay sẵn, không đổi hình học. Brim ngoài 4-6 mm nếu cần.',
 'Support: kiểm tra preview, dùng cục bộ và lấy ra được. Tránh support trong lỗ vít, khe đai ốc và trên mặt tì PCB. Báo lại nếu không thể giữ các mặt chức năng sạch.'
]: y=paragraph(s,y)
c.drawImage(str(REF/'print_orientation.png'),72,80,width=W-144,height=280,preserveAspectRatio=True,anchor='c')
text('STL đặt sẵn: mặt bên xuống bàn, cổ kê nằm ngang.',62,68,10,True)
text('Tấm xanh nhạt là bàn in minh họa, không nằm trong STL.',62,34,8)
text('Đây là hướng đề xuất, chưa phải profile/G-code đã chạy thử.',62,49,9)
c.showPage()
title(2,'Kích thước chức năng và kiểm tra khi giao')
y=H-106
rows=[('Hạng mục','Kích thước / yêu cầu'),('Hai lỗ giữ bo','Tâm cách 15 mm; lỗ thông Ø2,7'),('Cổ kê','Ngoài Ø4,3; trong Ø2,7; thành 0,8'),('Giới hạn mặt tì','Không vượt Ø4,4; vành hiện tại 0,65 ≤ 0,7'),('Hốc đai ốc','AF5,3 × cao 2,2; đai ốc AF5 × dày 2'),('Khoảng tránh linh kiện','Bao nhô 1,9 mm; khe thiết kế tối thiểu 0,6'),('Cung dán / bề rộng','R14,2; dải dán dọc trục 8,5'),('PCB trên đỉnh vỏ','Mặt dưới bo cao hơn đỉnh vỏ danh nghĩa 6,3')]
for i,(a,b) in enumerate(rows):
    c.setFillColor(HexColor('#eaf1f5' if i%2==0 else '#ffffff'));c.rect(42,y-25,W-84,29,fill=1,stroke=0)
    text(a,49,y-15,9,i==0);text(b,213,y-15,9,i==0);y-=29
y-=12
for s in [
 'Giữ nguyên hình học Rev C. Lỗ M2,5 phải thông nhẹ, đai ốc trượt vào bằng tay, hai mặt đỡ đồng phẳng. Không để sợi nhựa bắc ngang hoặc ba via làm cấn bo.',
 'Báo khả năng dung sai trước in. Không tự áp dung sai ±0,2 làm cổ vượt Ø4,4. Bù co lỗ/elephant-foot bằng profile nếu cần; không scale toàn bộ, không khoan hoặc mài lại mặt chức năng.',
 'Mặt cong dựa trên CAD KP08 tham khảo, chưa xác nhận khít gối thật. Kiểm tra không bập bênh trước khi dán; không ép hoặc dùng keo dày để bù sai hình.'
]:y=paragraph(s,y)
c.drawImage(str(REF/'saddle_detail.png'),115,70,width=W-230,height=230,preserveAspectRatio=True,anchor='c')
text('Đế cần in; không in PCB, gối hoặc phần vít minh họa.',66,49,9)
c.showPage()
title(3,'Danh sách mua và cách lắp')
y=H-110
for i,row in enumerate(BOM,1):
    text(f'{i}. {row[0]}',42,y,11,True);y-=20
    for s in [row[1],f'Lắp: {row[2]}. Mua: {row[3]}.',row[4]]:y=paragraph(s,y,10)
    y-=10
for s in [
 'Long đền nylon Ø6 nằm ở mặt trống phía trên; có thể nhô khoảng 0,5 mm ra cạnh PCB. Kiểm tra không cấn giắc. Không dùng long đền Ø6 kê phía linh kiện xuống gối.',
 'Lắp: đưa đai ốc vào khe, đặt bo linh kiện xuống hốc, thêm long đền trên mặt trống, vặn hai vít nhẹ đều. Chưa có mô-men siết được xác nhận; không siết cong bo/nứt cổ.',
 'Tháo sensor: ngắt nguồn, rút giắc, tháo vít và đệm, nhấc bo. Đế dán ở lại trên gối; giữ đai ốc không rơi. Chưa chốt loại keo; cần loại lớp mỏng, cứng, tương thích vật liệu.',
 'Bộ file giữ nguyên hình học Rev C đã chấp nhận. Kiểm tra CAD không thay thế thử lắp, thử bền hoặc đo rung. Không có xác nhận tín hiệu tương đương CWRU.'
]:y=paragraph(s,y)
text('Nguồn tham khảo:',42,y-4,10,True);y-=23
sources=[('Prusa: vật liệu PETG','https://help.prusa3d.com/article/petg_2059'),('Prusa: hướng in / vách / support','https://help.prusa3d.com/article/modeling-with-3d-printing-in-mind_164135'),('Mecsu: đai ốc M2,5 AF5, dày 2','https://mecsu.vn/tan-inox-304-din934-m25/i/67320'),('Vital Parts: long đền nylon 2,7 × 6 × 0,5','https://www.vital-parts.co.uk/nylon-washers/36309-wa125-m25-ny-n')]
for label,url in sources:
    text(label,42,y,8);c.linkURL(url,(42,y-2,W-42,y+10),relative=0);y-=16
c.save()
# Append the existing assembled/exploded sheet; mark only that hardware appearance is schematic.
writer=PdfWriter()
for p in PdfReader(pdf).pages:writer.add_page(p)
for p in PdfReader(SRC/'assembly_instructions/ASSEMBLY_INSTRUCTIONS_rev_C.pdf').pages:writer.add_page(p)
with pdf.open('wb') as f:writer.write(f)
assert len(PdfReader(pdf).pages)==4

# Mesh/rotation/hash audit for the exact supplier bundle.
data=(OUT/'01_PRINT_THIS_RevC_side_down_mm.stl').read_bytes();n=struct.unpack_from('<I',data,80)[0]
edges=collections.Counter()
for i in range(n):
    f=struct.unpack_from('<12fH',data,84+50*i)
    vs=[tuple(round(v,5) for v in f[j:j+3]) for j in (3,6,9)]
    for a,b in [(0,1),(1,2),(2,0)]:edges[tuple(sorted((vs[a],vs[b])))]+=1
assert all(v==2 for v in edges.values())
shutil.copy2(ROOT/'scripts/package_kp08_rev_c_for_print.py',REF/'package_script.py')
audit={'approved_geometry':'Rev C - user approved; physical fit unverified','scale':1,'units':'mm',
 'rotation':'-90 deg about original Y then translate bounding minima to zero',
 'rotation_volume_error_mm3':abs(side.Volume()-source.Volume()),'stl_triangles':n,
 'stl_nonmanifold_edges':sum(v!=2 for v in edges.values()),'source_stl_sha256':hashlib.sha256(source_stl.read_bytes()).hexdigest(),
 'geometry_modified':False,'gcode_supplied':False,'slicer_profile_validated':False,
 'material_proposed':'PETG unfilled','washer_spec':'nylon 2.7 x 6 x 0.5 mm; top blank PCB face only',
 'pdf_pages':4,'files':{str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file() and p.name!='PACKAGE_MANIFEST.json'}}
(OUT/'PACKAGE_MANIFEST.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
archive=OUT.parent/'KP08_ADXL345_RevC_SEND_TO_PRINTER.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(OUT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive),'validation':{k:v for k,v in audit.items() if k!='files'}},indent=2))
