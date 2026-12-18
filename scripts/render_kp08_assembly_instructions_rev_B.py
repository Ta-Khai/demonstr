"""Opaque CAD assembly and exploded instructions; saddle Rev B unchanged."""
from pathlib import Path
import math
import cadquery as cq
import vtk
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/sensor_mount_kp08/rev_B'
OUT=BASE/'assembly_instructions'
OUT.mkdir(exist_ok=True)
body=cq.importers.importStep(str(BASE/'ADXL345_KP08_saddle_rev_B.step')).val()
pcb=cq.importers.importStep(str(BASE/'PCB_measured_envelope_rev_B.step')).val()
housing=cq.importers.importStep(str(BASE/'KP08_nominal_DISPLAY_ONLY.step')).val()
holes=[(-7.7,-5.5),(7.3,-5.5)]
def box(w,d,h,z,x=0,y=0):
    return cq.Workplane('XY').box(w,d,h,centered=(True,True,False)).translate((x,y,z)).val()
def nut(x,y):
    s=(cq.Workplane('XY').polygon(6,2*5/math.sqrt(3)).extrude(2)
       .rotate((0,0,0),(0,0,1),30).translate((x,y,30.2)).val())
    return s.cut(cq.Solid.makeCylinder(1.25,3,cq.Vector(x,y,30)))
def washer(x,y):
    return cq.Solid.makeCylinder(2.4,.5,cq.Vector(x,y,36.9)).cut(
        cq.Solid.makeCylinder(1.35,1,cq.Vector(x,y,34.6)))
def screw(x,y):
    shank=cq.Solid.makeCylinder(1.25,8,cq.Vector(x,y,29.4))
    head=cq.Solid.makeCylinder(2.25,1.4,cq.Vector(x,y,37.4))
    head=head.cut(box(3.2,.65,.7,38.2,x,y)).cut(box(.65,3.2,.7,38.2,x,y))
    return shank.fuse(head)
def actor(shape,color):
    vs,fs=shape.tessellate(.05)
    points=vtk.vtkPoints()
    for v in vs: points.InsertNextPoint(*v.toTuple())
    cells=vtk.vtkCellArray()
    for f in fs:
        t=vtk.vtkTriangle()
        for i,k in enumerate(f): t.GetPointIds().SetId(i,k)
        cells.InsertNextCell(t)
    poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells)
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(poly);normals.SetFeatureAngle(35)
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(normals.GetOutputPort())
    a=vtk.vtkActor();a.SetMapper(mapper)
    a.GetProperty().SetColor(*color);a.GetProperty().SetOpacity(1)
    a.GetProperty().SetInterpolationToPhong();a.GetProperty().SetAmbient(.25)
    a.GetProperty().SetDiffuse(.75);a.GetProperty().SetSpecular(.15)
    return a
ORANGE=(.97,.48,.10);BLUE=(.05,.34,.66);GOLD=(.83,.62,.17)
GRAY=(.55,.59,.62);WHITE=(.93,.92,.86);STEEL=(.65,.68,.71)
def render(name,items,position,focal,scale,size=(1100,1100),lines=()):
    r=vtk.vtkRenderer();r.SetBackground(1,1,1)
    for shape,color in items:r.AddActor(actor(shape,color))
    for a,b in lines:
        line=vtk.vtkLineSource();line.SetPoint1(*a);line.SetPoint2(*b)
        m=vtk.vtkPolyDataMapper();m.SetInputConnection(line.GetOutputPort())
        la=vtk.vtkActor();la.SetMapper(m);la.GetProperty().SetColor(.4,.45,.5)
        la.GetProperty().SetLineWidth(1);r.AddActor(la)
    cam=r.GetActiveCamera();cam.SetPosition(*position);cam.SetFocalPoint(*focal)
    cam.SetViewUp(0,0,1);cam.ParallelProjectionOn();cam.SetParallelScale(scale)
    win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(*size);win.AddRenderer(r)
    win.SetMultiSamples(4);r.ResetCameraClippingRange();win.Render()
    snap=vtk.vtkWindowToImageFilter();snap.SetInput(win);snap.Update()
    writer=vtk.vtkPNGWriter();writer.SetFileName(str(OUT/name));writer.SetInputConnection(snap.GetOutputPort());writer.Write()
    win.Finalize()

# Grey reference ring is DISPLAY ONLY; hardware positions match Rev B.
ring=cq.Solid.makeCylinder(10.5,10.5,cq.Vector(0,-5.25,15),cq.Vector(0,1,0))
ring=ring.cut(cq.Solid.makeCylinder(4,12,cq.Vector(0,-6,15),cq.Vector(0,1,0)))
assembled=[(housing,GRAY),(ring,(.28,.31,.34)),(body,ORANGE),(pcb,BLUE)]
for x,y in holes: assembled += [(nut(x,y),GOLD),(washer(x,y),WHITE),(screw(x,y),STEEL)]
render('assembled.png',assembled,(58,-100,75),(0,0,21),26)

exploded=[(body,ORANGE),(pcb.translate((0,0,10)),BLUE)]
lines=[]
for x,y in holes:
    exploded += [(nut(x,y).translate((0,-9,0)),GOLD),
                 (washer(x,y).translate((0,0,14)),WHITE),
                 (screw(x,y).translate((0,0,23)),STEEL)]
    lines += [((x,y,35.3),(x,y,58)),((x,y-9,31.2),(x,y,31.2))]
render('exploded.png',exploded,(55,-100,85),(0,-2,40),24,lines=lines)

# Section removes front half of one boss to reveal real captured nut and screw.
x,y=holes[0]
cut=box(18,18,20,23,x,y-9)
detail=[(body.cut(cut),ORANGE),(pcb.cut(cut),BLUE),
        (nut(x,y),GOLD),(washer(x,y),WHITE),(screw(x,y),STEEL)]
render('section.png',detail,(x+8,y-35,49),(x,y,32.5),7,size=(1100,850))

# Provide an actual assembly STEP with all fastening parts, not bare grey cylinders.
ass=cq.Assembly(name='opaque_assembly_with_hardware')
for i,(shape,color) in enumerate(assembled): ass.add(shape,name=f'part_{i}',color=cq.Color(*color))
ass.export(str(OUT/'Assembly_with_hardware_rev_B.step'))

W,H=2400,1700
canvas=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(canvas)
fontpath=Path('C:/Windows/Fonts/arial.ttf');boldpath=Path('C:/Windows/Fonts/arialbd.ttf')
def font(n,bold=False):return ImageFont.truetype(str(boldpath if bold else fontpath),n)
def txt(x,y,s,n=30,bold=False,fill='#182d40'):d.text((x,y),s,font=font(n,bold),fill=fill)
txt(55,25,'LẮP / THÁO SENSOR — ĐẾ KP08 REV B',54,True)
txt(55,96,'Bo màu đặc • Vít có rãnh chữ thập • Đai ốc màu vàng nằm trong khe cạnh đế',30)
def panel(x,y,w,h,title):
    d.rounded_rectangle((x,y,x+w,y+h),radius=18,outline='#51728c',width=3)
    txt(x+22,y+15,title,35,True)
panel(40,160,900,1010,'1. ĐÃ LẮP')
panel(965,160,1395,1010,'2. TÁCH CHI TIẾT — CÙNG MỘT ĐẾ')
im=Image.open(OUT/'assembled.png');im.thumbnail((870,870));canvas.paste(im,(55,230))
im=Image.open(OUT/'exploded.png');im.thumbnail((900,920));canvas.paste(im,(970,230))
txt(1870,305,'Hai vít M2,5 × 8',29,True)
txt(1870,420,'Hai vòng đệm',29,True)
txt(1870,460,'cách điện cứng',27)
txt(1870,560,'Bo: mặt trống lên',29,True)
txt(1870,605,'Linh kiện xuống hốc',27)
txt(1870,755,'Đế in 3D màu cam',29,True)
txt(1870,880,'Hai đai ốc M2,5',29,True,fill='#9b6915')
txt(1870,925,'Đưa vào từ cạnh',27)
# Arrow demonstrates direction, without pretending hardware visible through opaque PCB.
d.line((1810,910,1670,880),fill='#9b6915',width=5)
d.polygon([(1670,880),(1698,877),(1689,899)],fill='#9b6915')
txt(70,1098,'Đai ốc ở trong khe, dưới mỗi vít.',29)

panel(40,1195,900,405,'3. MẶT CẮT ĐỂ THẤY ĐAI ỐC')
im=Image.open(OUT/'section.png');im.thumbnail((470,350));canvas.paste(im,(48,1240))
txt(520,1280,'Vít từ trên xuống',27,True)
txt(520,1330,'Bo → điểm đỡ cứng',26)
txt(520,1380,'Đai ốc vàng trong khe',26,True,fill='#9b6915')
txt(520,1440,'Mặt cắt chỉ để xem;',24)
txt(520,1480,'không cắt đế khi lắp.',24)
panel(965,1195,1395,405,'THAO TÁC')
txt(990,1265,'Lắp: đưa hai đai ốc vào khe → đặt bo → thêm đệm → vặn hai vít.',30)
txt(990,1330,'Tháo: rút giắc khi đã ngắt nguồn → tháo hai vít và đệm → nhấc bo.',30)
txt(990,1395,'Khi thay gối: đế dán ở lại; chuyển bo sang đế giống nhau trên gối mới.',28)
txt(990,1460,'Đai ốc có thể tuột ra khi tháo vít: giữ lại để dùng tiếp.',28)
txt(990,1520,'Chạm nhẹ, không siết làm cong PCB hoặc ép linh kiện vào đế.',27,True)
txt(50,1630,'Hình từ CAD Rev B; chỉ làm rõ lắp ráp. Độ ôm vỏ và khoảng tránh linh kiện vẫn cần kiểm tra thực tế.',28)
canvas.save(OUT/'ASSEMBLY_INSTRUCTIONS_rev_B.png')
canvas.save(OUT/'ASSEMBLY_INSTRUCTIONS_rev_B.pdf',resolution=150)
print(OUT/'ASSEMBLY_INSTRUCTIONS_rev_B.png')
