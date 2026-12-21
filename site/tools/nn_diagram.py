# Generates the inline SVG for the "how the networks think" diagram.
W,H=640,430
o=[]
A=o.append
A(f'<svg class="nn-diagram" viewBox="0 0 {W} {H}" role="img" aria-labelledby="nnTitle nnDesc" xmlns="http://www.w3.org/2000/svg">')
A('<title id="nnTitle">How PAVANA\'s neural networks think</title>')
A('<desc id="nnDesc">Shape controls for camber and twist go into an ensemble of neural networks. Each network predicts the wing\'s drag. Where the predictions agree the model is confident; where they spread apart it is uncertain. The search sends the most promising and most uncertain shapes to the flow solvers, and each measured result is fed back to retrain the networks.</desc>')
A('''<defs>
<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#e8eef7"/></marker>
<linearGradient id="card" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="rgba(255,255,255,0.16)"/><stop offset="1" stop-color="rgba(255,255,255,0.05)"/></linearGradient>
</defs>''')
def text(x,y,s,cls="t",anchor="start"): A(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}">{s}</text>')
def box(x,y,w,h,cls="blk",r=12): A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" class="{cls}"/>')

# step labels
for x,n,s in [(20,"1","Shape in"),(200,"2","Ensemble thinks"),(452,"3","Drag out")]:
    text(x,24,f'{n} · {s}',"step")

# --- Column 1: airfoil + controls
box(20,40,150,250)
# airfoil sketch
import math
pts=[]
for i in range(41):
    x=i/40; t=0.12*5*(0.2969*math.sqrt(x)-0.126*x-0.3516*x**2+0.2843*x**3-0.1015*x**4)
    c=0.03*math.sin(math.pi*x)
    pts.append((x,c+t))
low=[(x,0.03*math.sin(math.pi*x)-0.12*5*(0.2969*math.sqrt(x)-0.126*x-0.3516*x**2+0.2843*x**3-0.1015*x**4)) for x in [i/40 for i in range(41)]]
sx=lambda x:35+x*120; sy=lambda y:95-y*170
d='M'+' L'.join(f'{sx(x):.1f},{sy(y):.1f}' for x,y in pts)+' L'+' L'.join(f'{sx(x):.1f},{sy(y):.1f}' for x,y in reversed(low))+' Z'
A(f'<path d="{d}" class="foil"/>')
# control handles on camber line
for x in [0.2,0.4,0.6,0.8]:
    A(f'<circle cx="{sx(x):.1f}" cy="{sy(0.03*math.sin(math.pi*x)):.1f}" r="3.5" class="handle"/>')
text(95,135,"airfoil section","small","middle")
chips=[("camber","×4"),("twist","root · kink · tip")]
y=158
for a,b in chips:
    box(32,y,126,40,"chip",8); text(44,y+17,a,"t"); text(44,y+32,b,"small"); y+=50
text(95,272,"a few numbers","small","middle")
text(95,286,"describe the wing","small","middle")

# arrow 1
A('<path d="M172,165 L196,165" class="arrow" marker-end="url(#ah)"/>')

# --- Column 2: stacked networks
layers=[3,5,5,1]
def net(ox,oy,front):
    w,h=200,210
    box(ox,oy,w,h,"net" if front else "net back",14)
    if not front: return
    xs=[ox+30+i*(w-60)/(len(layers)-1) for i in range(len(layers))]
    nodes=[]
    for li,n in enumerate(layers):
        col=[]
        for k in range(n):
            yy=oy+h/2+(k-(n-1)/2)*30
            col.append((xs[li],yy))
        nodes.append(col)
    for li in range(len(nodes)-1):
        for a in nodes[li]:
            for b in nodes[li+1]:
                A(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" class="edge"/>')
    for li,col in enumerate(nodes):
        for (x,yy) in col:
            cls="node in" if li==0 else ("node out" if li==len(nodes)-1 else "node")
            A(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="7" class="{cls}"/>')
    text(xs[0],oy+h-12,"shape","small","middle"); text(xs[-1],oy+h-12,"drag","small","middle")
for k in range(4,0,-1):
    net(200+k*8,40+k*8,False)
net(200,40,True)
text(304,292,"several networks, trained separately","small","middle")
text(304,306,"on 218,248 solver-measured wings","small","middle")

# arrow 2
A('<path d="M410,145 L446,145" class="arrow" marker-end="url(#ah)"/>')

# --- Column 3: predictions
box(452,40,168,250)
text(536,66,"each network votes","small","middle")
def strip(y0,vals,label,conf):
    A(f'<line x1="470" y1="{y0}" x2="602" y2="{y0}" class="axis"/>')
    xs=[470+v*132 for v in vals]
    lo,hi=min(xs),max(xs)
    A(f'<rect x="{lo-6:.1f}" y="{y0-11}" width="{hi-lo+12:.1f}" height="22" rx="11" class="band {"ok" if conf else "wide"}"/>')
    for x in xs: A(f'<circle cx="{x:.1f}" cy="{y0}" r="4.5" class="vote"/>')
    m=sum(xs)/len(xs); A(f'<line x1="{m:.1f}" y1="{y0-15}" x2="{m:.1f}" y2="{y0+15}" class="mean"/>')
    text(536,y0+32,label,"t","middle")
strip(108,[0.30,0.33,0.35,0.36,0.38],"agree → confident",True)
strip(190,[0.18,0.34,0.52,0.66,0.80],"disagree → uncertain",False)
text(470,262,"lower drag","small"); text(602,262,"higher","small","end")

# --- bottom loop
box(350,350,270,70,"blk act")
text(485,378,"Search picks the shapes with","t","middle")
text(485,396,"lowest predicted drag or most doubt","t","middle")
box(20,350,270,70,"blk act")
text(155,378,"Flow solvers measure them","t","middle")
text(155,396,"VSPAERO · SU2 RANS","small","middle")
A('<path d="M536,292 C536,320 536,330 536,346" class="arrow" marker-end="url(#ah)"/>')
A('<path d="M346,385 L294,385" class="arrow" marker-end="url(#ah)"/>')
A('<path d="M250,348 V316" class="arrow loop" marker-end="url(#ah)"/>')
text(242,338,"results retrain the networks","small loopt","end")
A('</svg>')
open('/tmp/gen/nn.svg','w').write('\n'.join(o))
