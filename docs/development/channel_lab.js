"use strict";
const byId = id => document.getElementById(id);
// A nonzero gap or separation can matter even at the far end of a slider.
const fmt = x => x !== 0 && Math.abs(x) < 0.001 ? x.toExponential(2) : x.toFixed(3);
function pct(x) {
  if (x > 0 && x < 0.0001) return "<0.01%";
  if (x < 1 && x > 0.9999) return ">99.99%";
  return (100*x).toFixed(2) + "%";
}
const seq = (end,fn) => Array.from({length:end+1},(_,i)=>fn(i));
const sources = {
  "GNN core": "https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/f3b2ef58f2185e631b4670fc924b1f2ef5e67b8b/docs/manuscript",
  "gnn-models": "https://github.com/ActiveInferenceInstitute/gnn-models/tree/07787fd681e856cdb6abaf07339103f81b7ae53c/docs/manuscript",
  "gnn-viz": "https://github.com/ActiveInferenceInstitute/gnn-viz/tree/e751f89d80c50beb675455053b910375d66f1868/docs/manuscript",
  "gnn-router": "https://github.com/ActiveInferenceInstitute/gnn-router/tree/41ac8f1b6983fbe1f797afee4d5c1bf0d4cac2d0/docs/manuscript",
  "gnn-execute": "https://github.com/ActiveInferenceInstitute/gnn-execute/tree/3b26a3f93fe602fbca75062df69f22ed5569d2cc/docs/manuscript",
  "gnn-orchestrate": "https://github.com/ActiveInferenceInstitute/gnn-orchestrate/tree/a47a2122231acc94d408333b28c2e6503c7bace2/docs/manuscript",
  "ActiveInferenceCategoryTheory": "https://github.com/ActiveInferenceInstitute/ActiveInferenceCategoryTheory/tree/01b8f3bfda1ff6b91e70584e032f7a4bf79b0b6e/docs/manuscript"
};
const cases = [
  {
    name:"Observation", title:"Where is free energy lowest?",
    lead:"The sensor reports 0 in 90% of state 0 cases and 20% of state 1 cases. Compare a trial belief with the posterior after one reading.",
    controls:[["Prior for state 0",1,99,50,100],["Reading",["0","1"],0],["Trial mass q",0,1000,500,1000]],
    preset:"Use posterior", formula:"F(q, o) = −log p(o) + KL(q ‖ p(s | o))",
    links:["GNN core"], boundary:"The action tensor stays fixed and unused. The KL gap conditions on one reading. Mutual information averages over both readings before observing either.",
    draw([p,o,q]) {
      const r = channels.observation(p,o,q);
      const rows = seq(200, i=>[i/200,channels.observation(p,o,i/200).freeEnergy,r.surprise]);
      return {rows, point:[q,r.freeEnergy,r.surprise], scale:Math.ceil(Math.max(rows[0][1],rows.at(-1)[1])*2)/2,
        x:"Trial probability of state 0",y:"Nats", names:["Variational free energy","Surprise"],
        stats:[["Posterior",pct(r.posterior)],["KL gap",fmt(Math.max(0,r.gap))],["Information",fmt(r.information)]],
        caption:"At q = "+fmt(r.posterior)+", free energy equals the surprise of "+fmt(r.surprise)+" nats. The current trial gives "+fmt(r.freeEnergy)+" nats.",
        next:[p,o,r.posterior]};
    }
  },
  {
    name:"Control", title:"When do two actions agree?",
    lead:"Read 0, predict with either control, then condition again. Both trajectories use the same readings and initial belief.",
    controls:[["Initial mass on state 0",0,300,75,300],["Second reading",["0","1","2"],2]],
    preset:"Go to 1/15",formula:"After reading 0, q = 6p / (1 + 5p). Before the second reading, r₀ − r₁ = q − 0.3.",
    links:["gnn-models","gnn-execute","gnn-viz"],boundary:"The curves are exact-model calculations up to floating-point rounding. Only the retained engine receipts establish native execution. Plots of the complementary state reverse the sign of the contrast.",
    draw([p,o]) {
      const [a,b]=channels.control(p,o);
      return {rows:seq(300,i=>[i/300,...channels.control(i/300,o)]),point:[p,a,b],
        x:"Prior probability of state 0",y:"Final probability of state 0",names:["Control 0","Control 1"],
        stats:[["Control 0",pct(a)],["Control 1",pct(b)],["Final difference",fmt(Math.abs(a-b)<1e-12?0:a-b)]],
        caption:"The controls agree at p = 1/15 for all three second readings. The likelihood ratio changes the size of the contrast while preserving its sign.",
        next:[1/15,o]};
    }
  },
  {
    name:"Dependence",title:"What do the marginals leave open?",
    lead:"Both sensors report an event. Their conditional probabilities are 0.8 and 0.6 under cold, 0.2 and 0.4 under warm. The two states have equal prior mass.",
    controls:[["Joint mass given cold, c",40,60,48,100],["Joint mass given warm, w",0,20,8,100]],
    preset:"Lowest posterior",formula:"P(cold | both) = c / (c + w)",
    links:["gnn-router"],boundary:"Joint masses lie in [0.4, 0.6] and [0, 0.2] because all four cells in each conditional table must be nonnegative. These bounds describe uncertainty about dependence, separate from sampling error.",
    draw([c,w]) {
      const row=x=>[x, channels.coupling(x,w),6/7];
      return {rows:seq(200,i=>row((400+i)/1000)),point:row(c),scale:1,floor:.6,
        x:"Joint probability given cold",y:"Posterior probability of cold",names:["Selected dependence","Conditional independence"],
        stats:[["Posterior",pct(row(c)[1])],["Sharp minimum","66.67%"],["Sharp maximum","100%"]],
        caption:"The solid curve holds the warm joint mass fixed. The dashed reference assumes both products, 0.48 and 0.08. It gives 6/7. The full interval requires varying both sliders.",
        next:[.4,.2]};
    }
  },
  {
    name:"Feedback",title:"Can a copy teach us anything?",
    lead:"A microphone and a lamp take even odds to 8 to 1. A receiver with that complete history already knows the returning message.",
    controls:[["Extra copies",0,6,1,1]],preset:"Remove copies",formula:"F = f(H)   ⇒   I(S ; F | H) = 0",
    links:["gnn-orchestrate","gnn-router","gnn-viz"],boundary:"The lower trajectory represents correct reuse with no new reading. The higher one illustrates a counting error. A recipient without the complete history could still learn from the message.",
    draw([n]){
      const row=i=>{const r=channels.feedback(i); return [i,r.correct,r.duplicated];};
      const point=row(n);
      return {rows:seq(6,row),point,integer:true,floor:.85,scale:1,
        x:"Number of extra copies",y:"Probability of ringing",names:["Preserved ancestry","False independence"],
        stats:[["Recorded",pct(point[1])],["Counterfactual",pct(point[2])],["Extra copies",n]],
        caption:"At one copy the false update gives 64/65. The counterfactual uses odds of 8 raised to one plus the number of copies. The y-axis starts at 0.85.",
        next:[0]};
    }
  },
  {
    name:"Inversion",title:"What survives a round trip?",
    lead:"Start with a distribution on two states, sample a reading and draw a replacement state. The Bayesian reverse channel uses a fixed reference prior.",
    controls:[["Reference prior",1,99,40,100],["Round trips",0,8,2,1]],preset:"One round trip",formula:"xₙ − p = λⁿ(x₀ − p)",
    links:["ActiveInferenceCategoryTheory"],boundary:"The probability of a smooth reading is 0.85 if rooted and 0.25 if floating. A reverse channel constructed once preserves the reference prior. This exercise makes no claims about observed learners.",
    draw([p,n]){
      const row=i=>[i,channels.reverse(p,1,i).state,channels.reverse(p,0,i).state];
      const rate=channels.reverse(p,0,0).rate;
      return {rows:seq(8,row),point:row(n),integer:true,
        x:"Number of round trips",y:"Probability of the rooted state",names:["Start rooted","Start floating"],
        stats:[["Fixed point",pct(p)],["Rate λ",fmt(rate)],["Distance",fmt(rate**n)]],
        caption:"Both endpoints approach the same prior. Their separation after "+n+" steps is "+fmt(rate**n)+". Recomputing the reverse channel for each new prior would change the experiment.",
        next:[p,1]};
    }
  }
];

const svg = byId("plot");
function add(tag, attributes, content) {
  const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key,value] of Object.entries(attributes)) item.setAttribute(key,value);
  if(content !== undefined) item.textContent = content;
  svg.append(item);
}
function plot(r) {
  svg.replaceChildren();
  add("title",{id:"plotTitle"},r.y+" by "+r.x.toLowerCase());
  add("desc",{id:"plotDescription"},r.caption);
  const lo=r.rows[0][0], hi=r.rows.at(-1)[0], top=r.scale||1, floor=r.floor||0;
  const X=x=>67+505*(x-lo)/(hi-lo);
  const Y=y=>280-232*(y-floor)/(top-floor);
  const line=(x1,y1,x2,y2,stroke="#dbe3e2",width=1)=>add("line",{x1,y1,x2,y2,stroke,"stroke-width":width});
  const text=(x,y,value,anchor="middle")=>add("text",{x,y,fill:"#365364","text-anchor":anchor,"font-size":16},value);
  text(67,24,r.y,"start");
  for(let i=0;i<=4;i++){
    const v=floor+(top-floor)*i/4;
    line(67,Y(v),572,Y(v));
    text(54,Y(v)+5,Number(v.toFixed(3)),"end");
  }
  const ticks=r.integer ? hi : 5;
  for(let i=0;i<=ticks;i++){
    const v=lo+(hi-lo)*i/ticks;
    text(X(v),304,Number(v.toFixed(2)));
  }
  text(320,337,r.x);
  const at=X(r.point[0]);
  line(at,44,at,280,"#8c9d9e",1.5);
  ["#066855","#b54718"].forEach((color,j)=>{
    const points=r.rows.map(row=>X(row[0])+","+Y(row[j+1])).join(" ");
    add("polyline",{points,fill:"none",stroke:color,"stroke-width":3.5,"stroke-linejoin":"round","stroke-dasharray":j?"9 6":"none"});
    if (r.integer) for(const row of r.rows) add("circle",{cx:X(row[0]),cy:Y(row[j+1]),r:4,fill:color});
    add("circle",{cx:at,cy:Y(r.point[j+1]),r:j?5:8,fill:color,stroke:"white","stroke-width":2});
  });
}
let current, values, result;
function draw(){
  result=current.draw(values);
  current.controls.forEach((spec,i)=>{
    const input=byId("c"+i);
    if(Array.isArray(spec[1])) input.value=String(values[i]);
    else {
      input.value=values[i]*spec[4];
      byId("o"+i).value=spec[4]===1?values[i]:fmt(values[i]);
      input.setAttribute("aria-valuetext",byId("o"+i).value);
    }
  });
  byId("stats").replaceChildren(...result.stats.map(([label,v])=>{
    const box=document.createElement("div");
    const number=document.createElement("b");
    number.textContent=v;
    box.append(label,number);
    return box;
  }));
  byId("legend").innerHTML=result.names.map((v,i)=>'<span><i class="'+(i?"second":"")+'"></i>'+v+"</span>").join("");
  byId("caption").textContent=result.caption;
  plot(result);
}
function activate(index){
  current=cases[index];
  document.querySelectorAll("nav button").forEach((el,i)=>el.setAttribute("aria-pressed",String(i===index)));
  byId("eyebrow").textContent="0"+(index+1)+"   /   "+current.name;
  for(const name of ["title","lead","preset","formula","boundary"]) byId(name).textContent=current[name];
  byId("links").replaceChildren();
  for(const key of current.links){
    const link=document.createElement("a");
    link.href=sources[key]; link.textContent=key; link.target="_blank"; link.rel="noopener";
    byId("links").append(link);
  }
  const controls=byId("controls");
  controls.replaceChildren();
  values=current.controls.map(([name,min,max,initial,scale],i)=>{
    const box=document.createElement("div");
    box.className="control";
    const select=Array.isArray(min);
    box.innerHTML=select ?
      '<label for="c'+i+'">'+name+'<select id="c'+i+'">'+min.map(x=>"<option>"+x+"</option>").join("")+"</select></label>" :
      '<label for="c'+i+'">'+name+'<output id="o'+i+'" for="c'+i+'"></output></label><input id="c'+i+'" type="range" min="'+min+'" max="'+max+'" step="1">';
    controls.append(box);
    byId("c"+i).addEventListener("input",e=>{
      values[i]=Number(e.target.value)/(scale||1);
      draw();
    });
    return select ? max : initial/scale;
  });
  draw();
}
cases.forEach((entry,i)=>{
  const button=document.createElement("button");
  button.innerHTML="<span>0"+(i+1)+"</span>"+entry.name;
  button.onclick=()=>activate(i);
  document.querySelector("nav").append(button);
});
byId("preset").onclick=()=>{values=result.next;draw();};
byId("reset").onclick=()=>activate(cases.indexOf(current));
byId("save").onclick=()=>{
  const controls=current.controls.map(spec=>spec[0]);
  const header=[result.x,...result.names,...controls.map(s=>"Selected "+s)];
  const data=[header,...result.rows.map(row=>[...row,...values])].map(row=>row.map(cell=>typeof cell==="number"?cell:JSON.stringify(cell)).join(",")).join("\n");
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([data+"\n"],{type:"text/csv"}));
  link.download="gnn-"+current.name.toLowerCase()+".csv";link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
activate(0);
