"""Generate a self-contained offline demo from the first split."""
from experiment import ROOT
from janet import calibrate, intervals
import numpy as np
import json

a=np.load(ROOT/'results/example.npz')
n=int(a['n'])
y,f=a['y'],a['pred']
payload=dict(y=y[n:].tolist(),f=f[n:].tolist(),ids=a['ids'].tolist(),models={})
for name in ['adaptive','fixed']:
    s=a[name]
    qs=[float(calibrate(y[:n],f[:n],s[:n],k)) for k in (1,2,3)]
    payload['models'][name]={'qs':qs,'s':s[n:].tolist()}
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>JANET · Прогноз на 12 часов</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1060px;padding:3vh 4vw;color:#162f45;background:#fcfdfc;font:16px/1.45 system-ui,sans-serif}
header{display:flex;justify-content:space-between;font-size:14px;color:#007469;font-weight:650}
h1{font-size:clamp(23px,3.8vw,36px);line-height:1.16;margin:18px 0 8px}p{margin:10px 0}nav,.legend{display:flex;gap:12px 24px;flex-wrap:wrap;align-items:center;margin:20px 0 12px}
select,button{background:white;border:1px solid #afc4cf;padding:7px 12px;border-radius:5px;font:inherit;color:#162f45;cursor:pointer}
button[aria-pressed=true]{background:#006c63;border-color:#006c63;color:white}
.note{font-size:14px;color:#456074}.legend{font-size:14px;justify-content:center;margin:0 0 5px}
#info{font-size:18px;font-weight:600}svg{display:block;width:100%;margin:auto}
footer{padding-top:8px;margin-top:16px;border-top:1px solid #cbd9db}
</style>
<header><span>JANET &nbsp; / &nbsp; Chinatown</span><span>Цель 90 %</span></header>
<h1>Сколько промахов допустимо за день?</h1>
<p>Прогноз по первым 12 часам. На графике показано число пешеходов за час.</p>
<nav><label>День <select id="day"></select></label>
<label>Модель <select id="model"><option value="adaptive">JANET</option><option value="fixed">JANET*</option></select></label>
<div>K &nbsp;<button data-k="1">1</button> <button data-k="2">2</button> <button data-k="3">3</button></div>
<button id="reset">Сначала</button></nav>
<p id="info" aria-live="polite"></p>
<svg id="plot" role="img" aria-label="График прогноза и фактического потока с полями интервалов" viewBox="0 0 920 300"></svg>
<div class="legend"><span style="color:#007469">● Факт</span><span>┄ Прогноз</span><span style="color:#406992">▰ Интервал</span><span style="color:#b34623">● Промах</span></div>
<p id="metrics"></p><footer class="note">Первое разбиение. Обучение на 120 днях, калибровка на 119 и проверка на 124. Порог q равен 108-й по возрастанию оценке калибровочных дней. На слайдах средние по 50 разбиениям.</footer>
<script>
const data=DATA;
const $=s=>document.getElementById(s);
const ks=[...document.querySelectorAll('button[data-k]')];
$('day').innerHTML=data.ids.map((v,i)=>'<option value="'+i+'">№ '+v+'</option>').join('');
let k=1;
function calc(i,model,k){
 const s=data.models[model],q=s.qs[k-1],f=data.f[i],y=data.y[i];
 const lo=f.map((a,j)=>a-q*s.s[i][j]),hi=f.map((a,j)=>a+q*s.s[i][j]);
 const bad=y.map((a,j)=>a<lo[j]||a>hi[j]);
 return {y,f,q,lo,hi,bad,m:bad.filter(Boolean).length}
}
function render(){
 ks.forEach(b=>b.setAttribute('aria-pressed',+b.dataset.k===k));
 const i=+$('day').value, model=$('model').value;
 const {lo,hi,q,y,f,bad,m}=calc(i,model,k);
 const ok=data.ids.filter((_,t)=>calc(t,model,k).m<k).length;
 const hours=bad.flatMap((b,j)=>b?[j+12+':00']:[]);
 $('info').style.color=m<k?'#007469':'#b34623';
 $('info').textContent=(m<k?'Условие выполнено. ':'Условие нарушено. ')+'Промахов '+m+', допустимо '+(k-1)+'. '+hours.join(', ');
 $('metrics').textContent='Порог q = '+q.toFixed(3).replace('.',',')+'. Критерий M < '+k+' выполнен для '+ok+' из 124 тестовых дней ('+(ok/124*100).toFixed(1).replace('.',',')+' %).';
 let low=Math.min(0,...lo),high=Math.max(...y,...hi),step=Math.ceil((high-low)/5/100)*100;
 low=Math.floor(low/step)*step; high=Math.ceil(high/step)*step;
 const X=j=>65+j*75,Y=v=>258-234*(v-low)/(high-low),pt=(v,j)=>X(j)+','+Y(v);
 let html='';
 for(let v=low;v<=high;v+=step)html+='<path d="M60 '+Y(v)+' H904" stroke="#d7e1e5"/><text x="50" y="'+(Y(v)+5)+'" text-anchor="end">'+v+'</text>';
 html+='<polygon fill="#c6daeb" points="'+hi.map(pt).concat(lo.map(pt).reverse()).join(' ')+'"/>';
 for(const a of [f,y])html+='<polyline fill="none" stroke="'+(a===f?'#162f45':'#007469')+'" stroke-width="2.7" stroke-dasharray="'+(a===f?'7 4':'none')+'" points="'+a.map(pt).join(' ')+'"/>';
 y.forEach((v,j)=>{html+='<circle cx="'+X(j)+'" cy="'+Y(v)+'" r="'+(bad[j]?6:4.5)+'" fill="'+(bad[j]?'#b34623':'#007469')+'"><title>'+v+' чел., интервал ['+lo[j].toFixed(1)+'; '+hi[j].toFixed(1)+']</title></circle><text x="'+X(j)+'" y="286" text-anchor="middle">'+(12+j)+':00</text>'});
 $('plot').innerHTML='<g font-size="15" fill="#284555">'+html+'</g>';
}
ks.forEach(b=>b.onclick=()=>{k=+b.dataset.k;render()});
$('model').onchange=$('day').onchange=render;
$('reset').onclick=()=>{k=1;$('day').value=0;$('model').value='adaptive';render()};
$('reset').onclick();
</script></html>"""
(ROOT/'demo.html').write_text(page.replace('=DATA;', '='+json.dumps(payload,separators=(',',':'),allow_nan=False)+';'))
