"use strict";
const $ = id => document.getElementById(id);
const fmt = (x, digits=3) => x.toLocaleString("ru-RU", {maximumFractionDigits:digits});
const pct = v => v>0.9995 && v<1 ? "> 99,95 %" : fmt(100*v,1)+" %";
const tickLabel = v => Math.abs(v)>=10000 ? v.toExponential(0) : fmt(v,3);
const colors = {ink:"#172e42", teal:"#00766b", blue:"#365dc0", red:"#bd452c",
                gray:"#768d9e", line:"#dce5eb", gold:"#ba7410"};
const descriptions = {
  Chinatown:["Пешеходы в Чайна-тауне", "Человек за час"],
  ItalyPowerDemand:["Суточное потребление электроэнергии в Италии", "Нормированная нагрузка"],
  TwoLeadECG:["Фрагмент электрокардиограммы", "Нормированная амплитуда"],
  FreezerSmallTrain:["Энергопотребление морозильной камеры", "Нормированная нагрузка"]
};
const state = {name:"Chinatown", predictor:"Ridge", model:"JANET", mode:1, k:3, target:90, index:0};
let data, model;

function decode(s) {
  const value=atob(s);
  const bytes=new Uint8Array(value.length);
  for(let i=0;i<bytes.length;i++) bytes[i]=value.charCodeAt(i);
  return new Float64Array(bytes.buffer);
}
function selectDataset(name) {
  state.name = name;
  data = raw[name];
  if (typeof data.series === "string") {
    data.series = decode(data.series);
  }
  state.k = Math.min(state.k, data.h);
  state.index = name === "Chinatown" ? data.ids.indexOf(28) : 0;
  $("example").replaceChildren(...data.ids.map((v,i)=>new Option("№ "+v,i)));
  $("dataset").value = name;
  $("k").max = data.h;
  const [title] = descriptions[name];
  $("desc").textContent = title+" · "+data.t+" наблюдений в истории, "+data.h+" шагов прогноза."
      +(name==="Chinatown" ? "" : " Восстанавливаем продолжение нормированной записи.");
  $("seriesTitle").textContent = title;
  $("sizes").textContent = `${name} · Обучение на ${data.train} траекториях, калибровка на ${data.n}, проверка на ${data.ids.length}. Номера соответствуют строкам исходных данных после объединения TRAIN и TEST, начиная с нуля.`;
  render();
}

// The calibration scores for each K are stored in ascending order.
function calculate(i) {
  const {h,t,n,series,forecast} = data;
  const {k,target} = state;
  const scores = model.cal.subarray((k-1)*n,k*n);
  const j = Math.ceil((n+1)*target/100);
  const q = scores[j-1];
  const values = Array.from(series.subarray(i*(h+t),(i+1)*(h+t)));
  const y = values.slice(t);
  const f = Array.from(forecast.subarray(i*h,(i+1)*h));
  const offset = model.scale.length === h ? 0 : i*h;
  const s = Array.from(model.scale.subarray(offset,offset+h));
  const lo = f.map((v,r)=>v-q*s[r]), hi = f.map((v,r)=>v+q*s[r]);
  const z = y.map((v,r)=>Math.abs(v-f[r])/s[r]);
  const order = z.map((_,r)=>r).sort((a,b)=>z[b]-z[a]);
  const score = z[order[k-1]];
  const bad = z.map(v=>v>q);
  const misses = bad.filter(Boolean).length;
  const tail = scores.reduce((sum,v)=>sum+(v>=score),0);
  const p = (tail+1)/(n+1);
  const ok = misses<k;
  if (ok !== (score<=q) || ok !== ((tail+1)*100>(100-target)*(n+1))) {
    throw Error("Несогласованность трёх критериев");
  }
  return {scores,j,q,values,y,f,s,lo,hi,z,order,score,bad,misses,tail,p,ok};
}

// SVG primitives use the real container width so labels keep their size on mobile.
const text = (x,y,v,anchor="middle")=>`<text x="${x}" y="${y}" text-anchor="${anchor}">${v}</text>`;
const line = (x,y,a,b,c=colors.line,dash="",width=1)=>`<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="${c}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
const rect = (x,y,w,h,fill)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
const circle = (x,y,c,r=4,outline=1)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="${outline}"/>`;
const points = (v,X,Y,start=0)=>v.map((a,i)=>X(i+start)+","+Y(a)).join(" ");
const path = (pts,c,dash="",width=2.3)=>`<polyline points="${pts}" stroke="${c}" fill="none" stroke-width="${width}" stroke-linejoin="round" stroke-dasharray="${dash}"/>`;
function draw(id,w,h,content,label) {
  $(id).innerHTML = `<svg role="img" aria-label="${label}" viewBox="0 0 ${w} ${h}">${content}</svg>`;
}
function hover(id,index,describe,click) {
  const el=$(id), tip=$("tip");
  const hit = ev=>index(ev.clientX-el.getBoundingClientRect().left);
  el.onpointermove = ev=>{
    tip.innerHTML=describe(hit(ev)); tip.hidden=false;
    tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-8,ev.clientX+13))+"px";
    tip.style.top=Math.max(4,Math.min(innerHeight-tip.offsetHeight-8,ev.clientY+12))+"px";
  };
  el.onpointerleave=()=>tip.hidden=true;
  if(click) el.onclick=ev=>click(hit(ev));
}
function axis(min,max,count=4) {
  const unit=(max-min || 1)/count, magnitude=10**Math.floor(Math.log10(unit));
  const step=([1,2,2.5,5,10].find(v=>v*magnitude>=unit) || 10)*magnitude;
  const low=Math.floor(min/step), high=Math.ceil(max/step);
  return Array.from({length:high-low+1},(_,i)=>(low+i)*step);
}
function forecast(c) {
  const {t,h} = data;
  const w=$("series").clientWidth, left=48, right=w-16, top=40, bottom=240;
  const large = c.q > 10000;
  const transform = v=>large ? Math.sign(v)*Math.log10(1+Math.abs(v)) : v;
  const inverse = v=>large ? Math.sign(v)*(10**Math.abs(v)-1) : v;
  const ticks=axis(transform(Math.min(...c.values,...c.lo)),transform(Math.max(...c.values,...c.hi)),5);
  $("units").textContent=descriptions[state.name][1]+" · "+(state.name==="Chinatown" ? "часы суток" : "номер наблюдения")+
    (large ? " · симметричная логарифмическая шкала по вертикали" : "");
  const X=i=>left+i*(right-left)/(t+h-1);
  const Y=v=>bottom-(transform(v)-ticks[0])*(bottom-top)/(ticks.at(-1)-ticks[0]);
  const split=X(t-.5);
  const time=i=>state.name==="Chinatown" ? i+":00" : i+1;
  let html=rect(split,top,right-split,bottom-top,"#f0f6ff");
  html+=text((left+split)/2,25,"История · "+t)+text((right+split)/2,25,"Прогноз · "+h);
  for(const v of ticks) {
    const a=inverse(v);
    html+=line(left,Y(a),right,Y(a))+text(left-8,Y(a)+4,tickLabel(a),"end");
  }
  const step=Math.ceil((t+h)/Math.max(3,Math.floor((right-left)/55)));
  for(let i=0;i<t+h;i+=step) html+=text(X(i),bottom+20,time(i));
  html+=line(split,top,split,bottom,colors.gray,"4 4");
  html+=`<polygon points="${points(c.hi,X,Y,t)} ${points(c.lo,X,Y,t).split(" ").reverse().join(" ")}" fill="#bdd8fc" fill-opacity=".85"/>`;
  html+=path(points(c.values.slice(0,t),X,Y),colors.gray);
  html+=path(points(c.f,X,Y,t),colors.blue,"6 4");
  html+=path(points(c.values.slice(t-1),X,Y,t-1),colors.teal);
  c.y.forEach((v,r)=>{
    if(c.bad[r] || h<=42) html+=circle(X(t+r),Y(v),c.bad[r]?colors.red:colors.teal,
        (c.bad[r] ? 5.4 : 3.9) * (h>45 ? .55 : 1), h>45 ? 0 : 1);
  });
  draw("series",w,270,html,"История, прогноз, интервалы и наблюдения");
  hover("series",x=>Math.max(0,Math.min(h+t-1,Math.round((x-left)/(X(1)-left)))),i=>{
    const r=i-t;
    const label=state.name==="Chinatown"?time(i):"Точка "+time(i);
    const head=`<b>${label}</b> · факт ${fmt(c.values[i])}`;
    return r<0?head:head+`<br>Прогноз ${fmt(c.f[r])}<br>Интервал [${fmt(c.lo[r])}; ${fmt(c.hi[r])}]<br>Масштаб ${fmt(c.s[r])}<br>${c.bad[r]?"Промах":"Попадание"}`;
  });
}
function curves() {
  const {k,mode,target}=state, h=data.h;
  const rows=model.curves[target][mode], cur=rows[k-1];
  const labels=["M < K","Полное","По точкам"];
  const classes=["teal","blue","gold"];
  $("sample").textContent=(mode?"Средние по 10 случайным разбиениям":"Первое разбиение")+
    " · "+data.ids.length+" тестовых траекторий на разбиение · "+state.model+" · K = "+k;
  $("stats").innerHTML=labels.map((v,i)=>`<span class="${classes[i]}">${v} <b>${pct(cur[i])}</b></span>`).join("");
  $("widthStats").innerHTML=`<span class="blue">Средняя ширина <b>${fmt(cur[3])}</b></span>При K = 1 &nbsp;${fmt(rows[0][3])}`;
  $("widthText").textContent=k===1?"Все шаги должны попасть в интервалы.":"Сужение относительно K = 1 составляет "+pct(1-cur[3]/rows[0][3])+".";
  $("coverageText").textContent="Пунктир показывает цель "+target+" %."+(mode?"":" Успешны "+Math.round(cur[0]*data.ids.length)+" из "+data.ids.length+" траекторий.");
  for(const id of ["coverage","width"]) {
    const isCov=id==="coverage", w=$(id).clientWidth, right=w-15, left=47, top=19, bottom=180;
    const log=!isCov && rows[0][3]/rows.at(-1)[3] > 1000;
    const ticks=isCov?[0,.25,.5,.75,1]:axis(0,rows[0][3]);
    if (log) {
      ticks.length=0;
      const start=Math.floor(Math.log10(rows.at(-1)[3])), end=Math.ceil(Math.log10(rows[0][3]));
      for(let exponent=start; exponent<=end; exponent+=2) ticks.push(10**exponent);
      if(ticks.at(-1)<rows[0][3]) ticks.push(10**end);
      $("widthText").textContent+=" Логарифмическая шкала. На отдельных разбиениях почти нулевой прогноз масштаба резко увеличивает калибровочный порог и ширину.";
    }
    const ratio=v=>log?Math.log(v/ticks[0])/Math.log(ticks.at(-1)/ticks[0]):v/ticks.at(-1);
    const X=i=>left+i*(right-left)/(h-1), Y=v=>bottom-ratio(v)*(bottom-top);
    let html="";
    for(const a of ticks) html+=line(left,Y(a),right,Y(a))+text(left-7,Y(a)+4,isCov?pct(a):tickLabel(a),"end");
    const count=Math.min(h-1,Math.floor((right-left)/46));
    for(let i=0;i<=count;i++) {
      const v=Math.round(i*(h-1)/count);
      html+=text(X(v),bottom+18,v+1);
    }
    html+=text((left+right)/2,bottom+36,"K");
    if(isCov) html+=line(left,Y(target/100),right,Y(target/100),colors.gray,"4 4",1.5);
    html+=line(X(k-1),top,X(k-1),bottom,colors.ink,"3 3");
    for(const col of isCov?[2,1,0]:[3]) {
      const color=colors[classes[col]||"blue"];
      html+=path(points(rows.map(r=>r[col]),X,Y),color);
      html+=circle(X(k-1),Y(cur[col]),color,5);
    }
    draw(id,w,221,html,isCov?"Три метрики покрытия по K":"Средняя ширина интервалов по K");
    hover(id,x=>Math.max(0,Math.min(h-1,Math.round((x-left)/(X(1)-left)))),i=>
      `<b>K = ${i+1}</b><br>${labels.map((s,l)=>s+" · "+pct(rows[i][l])).join("<br>")}<br>Ширина · ${fmt(rows[i][3])}`,
      i=>setK(i+1));
  }
}
function histogram(c) {
  const w=$("hist").clientWidth, left=40, right=w-12, top=17, bottom=184;
  const max=Math.max(c.scores.at(-1),c.score)*1.04;
  // Compress only long tails. The marker positions always use the same transform.
  const log=max>15*c.scores[Math.floor(data.n*.75)];
  const T=log?Math.log1p:x=>x, inv=log?Math.expm1:x=>x;
  const X=v=>left+T(v)*(right-left)/T(max);
  const bins=Math.min(32,Math.floor((right-left)/16)), bw=(right-left)/bins;
  const counts=Array(bins).fill(0);
  for(const a of c.scores) counts[Math.min(bins-1,Math.floor(T(a)/T(max)*bins))]++;
  const ticks=axis(0,Math.max(...counts));
  const Y=v=>bottom-v*(bottom-top)/ticks.at(-1);
  let html="";
  for(const a of ticks) html+=line(left,Y(a),right,Y(a))+text(left-7,Y(a)+4,fmt(a),"end");
  counts.forEach((v,i)=>html+=rect(left+i*bw+1,Y(v),bw-2,bottom-Y(v),"#a9c7ef"));
  for(let i=0;i<5;i++){
    const a=inv(i*T(max)/5);
    html+=text(X(a),bottom+20,tickLabel(a));
  }
  html+=line(X(c.q),top,X(c.q),bottom,colors.blue,"5 3",3);
  html+=line(X(c.score),top,X(c.score),bottom,colors.red,"",2);
  html+=text((right+left)/2,bottom+42,log?"Ошибка S · шкала ln(1 + S)":"Ошибка S");
  draw("hist",w,235,html,"Число калибровочных траекторий по величине ошибки");
  $("histKey").innerHTML=`<span class="blue dash">Порог q = ${fmt(c.q)}</span><span class="red">S<sub>new</sub> = ${fmt(c.score)}</span>`;
  hover("hist",x=>Math.max(0,Math.min(bins-1,Math.floor((x-left)/bw))),i=>
    `[${fmt(inv(i*T(max)/bins))}; ${fmt(inv((i+1)*T(max)/bins))})<br>Траекторий · ${counts[i]}`);
}
function explain(c) {
  const {n}=data, {k,target}=state, alpha=(100-target)/100;
  const title=c.ok?"Критерий выполнен":"Критерий нарушен";
  $("status").classList.toggle("bad",!c.ok);
  $("status").innerHTML=`<b>${title}</b><span>Промахов <b>${c.misses}</b> из ${data.h} · допустимо <b>${k-1}</b></span><a href="#math">p = ${fmt(c.p,4)} · разбор ↓</a>`;
  $("switch").textContent=c.ok?"Найти неудачу":"Найти успех";
  $("calDesc").textContent=`Первое разбиение · № ${data.ids[state.index]} · ${labels[state.predictor]} · ${state.model} · K = ${k}. Для каждой траектории берём ${k}-ю по величине ошибку |y − f| / s.`;
  $("rank").innerHTML=`<h3>1. Находим порог</h3>
    <div class="math">j = ⌈${n+1} × ${fmt(target/100)}⌉ = ${c.j} &nbsp; q = ${fmt(c.q)}</div>
    <p>Сортируем ${n} калибровочных ошибок по возрастанию. Порог равен ошибке на позиции j.</p>
    <h3>2. Считаем верхний ранг</h3>
    <div class="math">p = (1 + ${c.tail}) / ${n+1} ≈ ${fmt(c.p,5)}</div>
    <p>Число калибровочных ошибок не меньше S<sub>new</sub> равно ${c.tail}. Ещё одна единица учитывает саму тестовую траекторию. Малое p указывает на необычно большую ошибку.</p>`;
  $("proof").classList.toggle("bad",!c.ok);
  $("proof").innerHTML=`<b>${title} · ${c.ok?"все три условия истинны":"все три условия ложны"}</b>
    <div class="math">M &lt; K &nbsp; ⇔ &nbsp; S<sub>new</sub> ≤ q &nbsp; ⇔ &nbsp; p &gt; α</div>
    <div class="math">${c.misses} &lt; ${k} &nbsp; ⇔ &nbsp; ${fmt(c.score,5)} ≤ ${fmt(c.q,5)} &nbsp; ⇔ &nbsp; ${c.tail+1}/${n+1} &gt; ${fmt(alpha)}</div>
    <p>Границы включены. Сравнения выполняются до округления. Для построения интервалов достаточно q. Ранг p позволяет связать событие успеха с уровнем риска α.</p>`;
  $("table").innerHTML=`<p>Выделена строка с K-й по величине нормированной ошибкой. Красным отмечены промахи.</p>
    <table><thead><tr>${["Шаг","Факт","Прогноз","Масштаб","Нижняя","Верхняя","Ошибка / s","Ранг ↓"].map(s=>"<th>"+s+"</th>").join("")}</tr></thead>
    <tbody>${c.y.map((y,i)=>`<tr class="${c.bad[i]?"miss":""} ${i===c.order[k-1]?"selected":""}">${[i+1,y,c.f[i],c.s[i],c.lo[i],c.hi[i],c.z[i],c.order.indexOf(i)+1].map(v=>"<td>"+(v>0&&v<.0001?v.toExponential(2):fmt(v,4))+"</td>").join("")}</tr>`).join("")}</tbody></table>`;
}
function comparePredictors() {
  const {predictor,model:method,mode,k,target}=state;
  const rows=Object.entries(data.predictors).map(([name,entry])=>{
    const [success,joint,point,width,base,baseWidth]=entry.models[method].curves[target][mode][k-1];
    const delta=100*success-target;
    const mark=`<span class="meter"><i style="left:${target}%"></i><b style="left:${100*success}%"></b></span>`;
    return `<tr class="${predictor===name?"selected":""}">
      <td><button data-name="${name}" aria-pressed="${predictor===name}">${labels[name]}</button></td>
      <td>${fmt(entry.mae[mode])}</td><td>${pct(base)}</td>
      <td>${mark}<strong>${pct(success)}</strong></td>
      <td>${delta>0?"+":""}${fmt(delta,1)}</td>
      <td>${fmt(baseWidth)}</td><td>${fmt(width)}</td></tr>`;
  });
  $("modelRows").innerHTML=rows.join("");
  $("methodHead").textContent="Покрытие "+method;
  $("methodHead").parentNode.lastElementChild.textContent="Ширина "+method;
  $("summary").textContent=`${state.name} · ${mode?"Средние по 10 разбиениям":"Первое разбиение"} · Цель ${target} % · K = ${k} · допустимо до ${k-1} промахов.`;
  $("modelNote").textContent=notes[predictor];
}
const labels={Naive:"Наивная",Ridge:"Ridge",ARIMA:"ARIMA",LSTM:"LSTM",CatBoost:"CatBoost",Transformer:"Transformer"};
const notes={
  Naive:"Наивный прогноз повторяет последнее наблюдение на каждом шаге.",
  Ridge:"Линейная регрессия со штрафом 10 даёт отдельный прогноз для каждого шага.",
  ARIMA:"ARIMA(1,1,0) прогнозирует приращения. Коэффициент общий для всех обучающих рядов.",
  CatBoost:"32 дерева глубины 4 совместно прогнозируют все шаги горизонта.",
  LSTM:"Однослойная LSTM по последнему скрытому состоянию прогнозирует сразу весь горизонт.",
  Transformer:"Один блок внимания обрабатывает до 16 фрагментов истории и выдаёт весь прогноз."
};
$("predictor").replaceChildren(...Object.entries(labels).map(([v,label])=>new Option(label,v)));
$("predictor").onchange=e=>{state.predictor=e.target.value;render();};
$("modelRows").onclick=e=>{
  const button=e.target.closest("button[data-name]");
  if(button){state.predictor=button.dataset.name;render();}
};

function render() {
  const selected=data.predictors[state.predictor];
  if(typeof selected.forecast==="string") selected.forecast=decode(selected.forecast);
  data.forecast=selected.forecast;
  model=selected.models[state.model];
  if(typeof model.cal==="string") {
    model.cal=decode(model.cal);
    model.scale=decode(model.scale);
  }
  $("predictor").value=state.predictor;
  comparePredictors();
  $("tip").hidden=true;
  $("k").value=state.k;
  $("kLabel").textContent="K = "+state.k+" / "+data.h;
  $("example").value=state.index;
  $("level").value=state.target;
  $("minus").disabled=state.k===1;
  $("plus").disabled=state.k===data.h;
  $("switch").disabled=false;
  for(const button of document.querySelectorAll("[data-v]")) {
    const v=button.parentNode.id==="models"?state.model:state.mode;
    button.setAttribute("aria-pressed",button.dataset.v===String(v));
  }
  const c=calculate(state.index);
  forecast(c); curves(); histogram(c); explain(c);
}
function setK(k) {
  state.k=Math.min(data.h,Math.max(1,k));
  render();
}
function move(step) {
  state.index=(state.index+step+data.ids.length)%data.ids.length;
  render();
}
$("dataset").replaceChildren(...Object.keys(raw).map(s=>new Option(s,s)));
$("dataset").onchange=e=>selectDataset(e.target.value);
$("models").onclick=e=>{if(e.target.dataset.v){state.model=e.target.dataset.v;render();}};
$("mode").onclick=e=>{if(e.target.dataset.v){state.mode=+e.target.dataset.v;render();}};
$("example").onchange=e=>{state.index=+e.target.value;render();};
$("level").onchange=e=>{state.target=+e.target.value;render();};
$("k").oninput=e=>setK(+e.target.value);
$("minus").onclick=()=>setK(state.k-1);
$("plus").onclick=()=>setK(state.k+1);
$("prev").onclick=()=>move(-1);
$("next").onclick=()=>move(1);
$("switch").onclick=()=>{
  const ok=calculate(state.index).ok;
  for(let r=1;r<data.ids.length;r++) {
    if(calculate((state.index+r)%data.ids.length).ok!==ok) return move(r);
  }
  $("switch").disabled=true;
  $("switch").textContent="Нет примеров";
};
$("reset").onclick=()=>{
  Object.assign(state,{predictor:"Ridge",model:"JANET",mode:1,k:3,target:90});
  selectDataset("Chinatown");
};
window.addEventListener("resize",render);
selectDataset("Chinatown");
