// Static line art scales with the viewport without a continuous render loop.
const art=document.getElementById('backdrop');
function path(points,opacity){
  const line=document.createElementNS(art.namespaceURI,'path');
  line.setAttribute('d','M'+points.map(p=>p.map(Math.round).join(',')).join('L'));
  line.setAttribute('opacity',opacity);
  art.append(line);
}
const range=n=>Array.from({length:n+1},(_,i)=>i/n);
function mesh(x,y,w,h,phase){
  const point=(u,v)=>[
    x+w*u+15*Math.sin(3.8*v+phase+u*2.5),
    y+h*v+Math.sin(u*4.6+1.9*v+phase)*27+14*Math.cos(u*7.1+phase)*v
  ];
  for(const u of range(19))path(range(48).map(v=>point(u,v)),.13);
  for(const v of range(15))path(range(84).map(u=>point(u,v)),.13);
}
mesh(-80,-78,745,512,.1);
mesh(1070,450,690,518,2.7);
for(let i=0;i<16;i++){
  const r=385+i*44;
  path(range(110).map(t=>[114+r*1.24*Math.sin(t*2.3-.65),1000-r*Math.cos(t*2.3-.65)]),.056);
  path(range(100).map(t=>[1510+r*Math.cos(1.3+2*t),-60+r*Math.sin(1.3+2*t)]),.05);
}
