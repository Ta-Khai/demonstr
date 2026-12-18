"""Generate a review-stage saddle from audited vendor STEP crown geometry.

Run with tools/cad_design_env/Scripts/python.exe. No application files changed.
"""
from pathlib import Path
import json, math, hashlib
import cadquery as cq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/sensor_mount_kp08/rev_C'
OUT.mkdir(parents=True,exist_ok=True)
P={
 'status':'REVIEW_DESIGN_NOT_PHYSICALLY_VALIDATED',
 'units':'mm',
 'pcb':{'width':20.4,'depth':16.0,'thickness':1.6,'hole_diameter':3.0,
        'hole_pitch':15.0,'holes_xy':[[-7.7,-5.5],[7.3,-5.5]],
        'component_down_max':1.9,'orientation':'blank face/cable up; component face down'},
 'supplier_kp08':{'length':55,'foot_width':13,'height':29,'shaft_center_height':15,
   'body_front_width':30,'crown_axial_width':9.5,'hole_pitch':42,'mount_hole':4.8},
 'design':{'crown_radius':14.0,'crown_center_z':15.0,'radial_adhesive_allowance':0.2,
   'bond_axial_width':8.5,'body_width':22.8,'floor_z':30.7,'pcb_under_z':35.3,
   'component_clearance_floor':2.7,'boss_keepout_radius':3.6,'safe_annulus_from_hole_edge':0.7,'actual_contact_annulus':0.65,'component_to_wide_boss_gap':0.6,
   'top_contact_radius':2.15,'screw_clearance':2.7,'neck_min_wall':0.8,'shoulder_cone_height':0.6,
   'nut_nominal_AF':5.0,'nut_nominal_thickness':2.0,
   'nut_pocket_AF':5.3,'nut_pocket_z':[30.0,32.2],
   'hardware':'2 x M2.5x8 pan-head screws; 2 x M2.5 nuts AF5 t2; 2 x rigid insulating washers t0.5',
   'unverified':['actual KP08 crown profile vs vendor CAD',
                 'cable/connector clearance','printer/nut fit','adhesive/material bonding','dynamic response']}}
D=P['design']; holes=P['pcb']['holes_xy']

def box(w,d,h,z,x=0,y=0):
    return cq.Workplane('XY').box(w,d,h,centered=(True,True,False)).translate((x,y,z)).val()

# Upper deck overhangs the narrow crown; the lower bonded seat is only 8.5 mm wide axially.
body=box(22.8,8.5,7.7,23.0).fuse(box(22.8,16.0,1.0,29.7))
for x,y in holes:
    body=body.fuse(cq.Solid.makeCylinder(3.6,2.5,cq.Vector(x,y,29.7)))
    body=body.fuse(cq.Solid.makeCone(3.6,2.15,0.6,cq.Vector(x,y,32.2)))
    body=body.fuse(cq.Solid.makeCylinder(2.15,2.5,cq.Vector(x,y,32.8)))
seat_cutter=cq.Solid.makeCylinder(14.2,40,cq.Vector(0,-20,15),cq.Vector(0,1,0))
body=body.cut(seat_cutter)
for x,y in holes:
    hexagon=(cq.Workplane('XY').polygon(6,2*5.3/math.sqrt(3)).extrude(2.2)
             .rotate((0,0,0),(0,0,1),30).translate((x,y,30.0)).val())
    side_slot=box(5.3,8,2.2,30.0,x,y-4)
    body=body.cut(hexagon.fuse(side_slot))
    body=body.cut(cq.Solid.makeCylinder(1.35,12,cq.Vector(x,y,25)))
body=body.clean()

pcb=box(20.4,16,1.6,35.3)
for x,y in holes: pcb=pcb.cut(cq.Solid.makeCylinder(1.5,3,cq.Vector(x,y,35)))
# Nominal housing is DISPLAY ONLY. Full vendor reference files retained separately.
nominal=cq.Solid.makeCylinder(14,9.5,cq.Vector(0,-4.75,15),cq.Vector(0,1,0))
nominal=nominal.fuse(box(55,13,5,0))
nominal=nominal.cut(box(80,40,20,-20))
nominal=nominal.cut(cq.Solid.makeCylinder(4,30,cq.Vector(0,-15,15),cq.Vector(0,1,0)))
nominal=nominal.clean()

# Checks target design risks, not printer performance or bearing classification.
print('body status',body.isValid(),len(body.Solids()),[s.Volume() for s in body.Solids()],flush=True)
assert body.isValid() and len(body.Solids())==1 and body.Volume()>0
assert abs(math.dist(holes[0],holes[1])-15)<1e-9
assert (4.3-3)/2 <= 0.7
assert abs((4.3-2.7)/2-0.8)<1e-9
assert body.intersect(pcb).Volume()<1e-6
assert body.intersect(nominal).Volume()<1e-6
assert abs((35.3-1.9)-30.7-2.7)<1e-9
# Worst-case 1.9 mm component envelope everywhere except confirmed safe zones.
component_envelope=box(20.4,16,1.9,33.4)
for x,y in holes:
    component_envelope=component_envelope.cut(cq.Solid.makeCylinder(2.2,3,cq.Vector(x,y,33)))
component_overlap=body.intersect(component_envelope).Volume()
assert component_overlap<1e-6,component_overlap
hardware_checks=[]
for x,y in holes:
    nut=(cq.Workplane('XY').polygon(6,2*5/math.sqrt(3)).extrude(2)
         .rotate((0,0,0),(0,0,1),30).translate((x,y,30.2)).val())
    nut=nut.cut(cq.Solid.makeCylinder(1.25,3,cq.Vector(x,y,30)))
    insertion_max=max(body.intersect(nut.translate((0,delta,0))).Volume()
                      for delta in [-8,-6,-4,-2,0])
    screw=cq.Solid.makeCylinder(1.25,8,cq.Vector(x,y,29.4))
    check={'nut_body_overlap':body.intersect(nut).Volume(),
           'nut_insertion_max_overlap':insertion_max,
           'screw_nominal_housing_overlap':screw.intersect(nominal).Volume(),
           'screw_body_overlap':screw.intersect(body).Volume()}
    assert max(check.values())<1e-6,check
    hardware_checks.append(check)
roundtrip_path=OUT/'ADXL345_KP08_saddle_rev_C.step'
cq.exporters.export(body,str(roundtrip_path))
cq.exporters.export(body,str(OUT/'ADXL345_KP08_saddle_rev_C.stl'),tolerance=0.02,angularTolerance=0.1)
roundtrip=cq.importers.importStep(str(roundtrip_path)).val()
assert roundtrip.isValid() and len(roundtrip.Solids())==1
assert abs(roundtrip.Volume()-body.Volume())<1e-5
cq.exporters.export(pcb,str(OUT/'PCB_measured_envelope_rev_C.step'))
cq.exporters.export(nominal,str(OUT/'KP08_nominal_DISPLAY_ONLY.step'))
assembly=cq.Assembly(name='saddle_review')
assembly.add(nominal,name='nominal_housing_DISPLAY_ONLY',color=cq.Color(.55,.58,.6))
assembly.add(body,name='saddle',color=cq.Color(1,.45,.08))
assembly.add(pcb,name='measured_pcb_envelope',color=cq.Color(.05,.35,.7))
assembly.export(str(OUT/'Assembly_review_rev_C.step'))
bb=body.BoundingBox()
validation={'body_valid':body.isValid(),'solid_count':len(body.Solids()),'volume_mm3':body.Volume(),
 'bounding_box_mm':[bb.xlen,bb.ylen,bb.zlen], 'pcb_intersection_mm3':body.intersect(pcb).Volume(),
 'nominal_housing_intersection_mm3':body.intersect(nominal).Volume(),
 'step_roundtrip_volume_error_mm3':abs(roundtrip.Volume()-body.Volume()),
 'hardware_checks_mm3':hardware_checks,'worst_case_component_overlap_mm3':component_overlap,'component_to_wide_boss_gap_mm':0.6,
 'neck_min_wall_mm':0.8,'contact_annulus_mm':0.65,'allowed_contact_annulus_mm':0.7,'neck_area_increase_percent':100*((4.3**2-2.7**2)/(4.0**2-2.8**2)-1),'floor_clearance_mm':2.7,'physical_fit_tested':False,'dynamic_response_tested':False,
 'nut_insertion_and_component_boss_clearance':'requires physical confirmation',
 'stl_sha256':hashlib.sha256((OUT/'ADXL345_KP08_saddle_rev_C.stl').read_bytes()).hexdigest()}
(OUT/'parameters.json').write_text(json.dumps(P,indent=2),encoding='utf-8')
(OUT/'geometry_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig=plt.figure(figsize=(16,10),layout='constrained')
gs=fig.add_gridspec(2,3)
ax=fig.add_subplot(gs[0,:2],projection='3d')
def mesh(ax,shape,color,alpha=1):
    vertices,faces=shape.tessellate(.15)
    vs=[v.toTuple() for v in vertices]
    poly=Poly3DCollection([[vs[i] for i in f] for f in faces],facecolors=color,alpha=alpha,shade=True)
    ax.add_collection3d(poly)
mesh(ax,nominal,'#a6adb2'); mesh(ax,body,'#f09832'); mesh(ax,pcb,'#1774b9',.8)
# Schematic component envelope is deliberately generic, not a substitute for measured keepouts.
mesh(ax,box(8,5,1.9,33.4,y=1),'#303438')
for x,y in holes:
    mesh(ax,cq.Solid.makeCylinder(2.25,1,cq.Vector(x,y,36.9)),'#89969f')
ax.set(xlim=(-28,28),ylim=(-10,10),zlim=(0,37))
ax.set_box_aspect((56,20,37)); ax.view_init(elev=22,azim=-75); ax.set_axis_off()
ax.set_title('Lắp tổng thể — vỏ gối hiển thị là mô hình danh nghĩa',fontweight='bold')

top=fig.add_subplot(gs[0,2]); top.set_aspect('equal')
top.add_patch(Rectangle((-11.4,-8),22.8,16,fc='#f7b55b',ec='#a96813'))
top.add_patch(Rectangle((-10.2,-8),20.4,16,fc='#1774b9',alpha=.45,ec='navy'))
for x,y in holes:
    top.add_patch(Circle((x,y),3.6,fill=False,ls='--',ec='red'))
    top.add_patch(Circle((x,y),2.15,fill=False,ec='black'))
    top.add_patch(Circle((x,y),1.5,fc='white',ec='navy'))
top.annotate('',xy=(7.3,-11.7),xytext=(-7.7,-11.7),arrowprops={'arrowstyle':'<->'})
top.text(-.2,-13,'15 mm',ha='center')
top.text(0,10,'Phía giắc cáp: để thoáng',ha='center')
top.set(xlim=(-15,15),ylim=(-15,13)); top.axis('off')
top.set_title('Mặt bằng PCB: 20,4 × 16; 2 lỗ Ø3',fontweight='bold')

sec=fig.add_subplot(gs[1,0]); sec.set_aspect('equal')
xs=[-11.4+i*22.8/200 for i in range(201)]
surface=[15+math.sqrt(14.2**2-x*x) for x in xs]
sec.fill_between(xs,surface,[30.7]*len(xs),color='#f7b55b')
sec.plot(xs,[15+math.sqrt(14**2-x*x) for x in xs],color='gray',lw=3)
sec.add_patch(Rectangle((-10.2,35.3),20.4,1.6,fc='#1774b9'))
sec.add_patch(Rectangle((-4,33.4),8,1.9,fc='#303438'))
sec.annotate('',xy=(5,30.7),xytext=(5,33.4),arrowprops={'arrowstyle':'|-|'})
sec.text(5.5,31,'2,7 khe hở giữa hốc',fontsize=9)
sec.text(0,36,'Mặt trống / giắc cáp hướng lên',ha='center',fontsize=9)
sec.text(0,21.5,'Cung lõm R14,2 = R14 tham khảo + 0,2 khe keo',ha='center',fontsize=9)
sec.set(xlim=(-14,17),ylim=(21,38)); sec.axis('off')
sec.set_title('Mặt cắt giữa hốc (mm)',fontweight='bold')

note=fig.add_subplot(gs[1,1:]); note.axis('off')
note.text(0,1,'KÍCH THƯỚC & ĐIỀU KIỆN THIẾT KẾ REV C',va='top',fontweight='bold',fontsize=13)
note.text(0,.86,
 '• PCB đo thực tế: 20,4 × 16 × 1,6; linh kiện nhô xuống tối đa 1,9 mm.\n'
 '• Hai tâm lỗ: x = −7,7 / +7,3; y = −5,5 (gốc tại giữa PCB).\n'
 '• Đỉnh KP08: z = 29; mặt đỡ PCB: z = 35,3 → nâng 6,3 mm.\n'
 '• Dải dán dọc trục 8,5 mm, nằm trong đỉnh vỏ rộng 9,5 mm.\n'
 '• Hai đai ốc M2,5 nạp từ cạnh; lỗ vít Ø2,7; không cần insert nhiệt.\n'
 '• Vật tư: 2 vít M2,5 × 8; 2 đai ốc AF5 dày 2; đệm cách điện 0,5.\n'
 '• Vùng tì Ø4,3: rộng 0,65 mm từ mép lỗ, nhỏ hơn giới hạn 0,7 mm.\n\n'
 'GIỚI HẠN: CAD nhà bán không trùng hoàn toàn KP08 của bạn.\n'
 'R14 là cơ sở tham khảo; chưa xác nhận độ khít thực tế và đáp ứng rung.\n'
 'Không ép bo, không lấp khe lớn bằng keo; phải kiểm tra trước khi dán.',
 va='top',linespacing=1.65,fontsize=10)
fig.suptitle('ĐẾ THẤP ADXL345 / KP08 — THIẾT KẾ ĐỂ DUYỆT, CHƯA NGHIỆM THU',fontweight='bold',fontsize=16)
fig.savefig(OUT/'SADDLE_REVIEW_rev_C.png',dpi=160)
fig.savefig(OUT/'SADDLE_REVIEW_rev_C.pdf')
plt.close(fig)
print(json.dumps(validation,indent=2))
