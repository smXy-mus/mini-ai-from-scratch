const $ = (id) => document.getElementById(id);
let texts = [];
let tokenizer = null;
let model = null;
let optimizer = null;
let tokenData = [];
let training = false;
let trainStep = 0;
let config = { blockSize: 32, batchSize: 2, nHead: 2, nEmbd: 32, nLayer: 1, learningRate: 0.0005 };
let weights = {};

function log(message) {
  const box = $("log");
  box.textContent += message + "\n";
  box.scrollTop = box.scrollHeight;
}
function status(message) { $("status").textContent = message; }

function trainBpe(input, target = 320, minFrequency = 2) {
  const enc = new TextEncoder();
  let sequences = input.map(s => Array.from(enc.encode(s))).filter(s => s.length);
  const merges = [];
  while (256 + merges.length < target) {
    const counts = new Map();
    for (const seq of sequences) for (let i=0;i<seq.length-1;i++) {
      const key = seq[i] + "," + seq[i+1];
      counts.set(key, (counts.get(key)||0)+1);
    }
    let best = null, bestCount = minFrequency - 1;
    for (const [key,count] of counts) if (count > bestCount) {
      best = key; bestCount = count;
    }
    if (!best) break;
    const pair = best.split(",").map(Number), id = 256 + merges.length;
    merges.push(pair);
    sequences = sequences.map(seq => {
      const out=[];
      for(let i=0;i<seq.length;) {
        if(i+1<seq.length && seq[i]===pair[0] && seq[i+1]===pair[1]) { out.push(id); i+=2; }
        else out.push(seq[i++]);
      }
      return out;
    });
  }
  return {format:"byte-bpe-v1", merges};
}
function encode(text, tok=tokenizer) {
  let a = Array.from(new TextEncoder().encode(text));
  const ranks = new Map(tok.merges.map((p,i)=>[p.join(","),256+i]));
  while(a.length>1) {
    let bestRank=Infinity, bestPair=null;
    for(let i=0;i<a.length-1;i++) {
      const key=a[i]+","+a[i+1], rank=ranks.get(key);
      if(rank!==undefined && rank<bestRank) {bestRank=rank;bestPair=key;}
    }
    if(bestPair===null) break;
    const pair=bestPair.split(",").map(Number), out=[];
    for(let i=0;i<a.length;) {
      if(i+1<a.length && a[i]===pair[0] && a[i+1]===pair[1]) {out.push(bestRank);i+=2;}
      else out.push(a[i++]);
    }
    a=out;
  }
  return a;
}
function decode(ids, tok=tokenizer) {
  const cache = new Map();
  function bytes(id) {
    if(id<256) return [id];
    if(cache.has(id)) return cache.get(id);
    const p=tok.merges[id-256];
    if(!p) return [];
    const v=bytes(p[0]).concat(bytes(p[1])); cache.set(id,v); return v;
  }
  const all=[]; for(const id of ids) all.push(...bytes(id));
  return new TextDecoder().decode(new Uint8Array(all));
}
function randn() {
  let u=0,v=0; while(!u)u=Math.random(); while(!v)v=Math.random();
  return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);
}
function variable(shape, scale, name, zeros=false, ones=false) {
  const size=shape.reduce((a,b)=>a*b,1), values=new Float32Array(size);
  if(ones) values.fill(1); else if(!zeros) for(let i=0;i<size;i++) values[i]=randn()*scale;
  const init=tf.tensor(values,shape);
  const v=tf.variable(init,true,name); init.dispose(); weights[name]=v; return v;
}
function buildModel(vocabSize, cfg=config) {
  for(const v of Object.values(weights)) v.dispose();
  weights={};
  const d=cfg.nEmbd, h=cfg.nHead, hd=d/h;
  const m={emb:variable([vocabSize,d],0.04,"emb"),pos:variable([cfg.blockSize,d],0.02,"pos"),
    lnF_g:variable([d],1,"lnF_g",false,true),lnF_b:variable([d],0,"lnF_b",true)};
  for(let l=0;l<cfg.nLayer;l++) {
    m["ln1g"+l]=variable([d],1,"ln1g"+l,false,true); m["ln1b"+l]=variable([d],0,"ln1b"+l,true);
    m["qkv"+l]=variable([d,3*d],1/Math.sqrt(d),"qkv"+l); m["qkvb"+l]=variable([3*d],0,"qkvb"+l,true);
    m["proj"+l]=variable([d,d],1/Math.sqrt(d),"proj"+l); m["projb"+l]=variable([d],0,"projb"+l,true);
    m["ln2g"+l]=variable([d],1,"ln2g"+l,false,true); m["ln2b"+l]=variable([d],0,"ln2b"+l,true);
    m["fc1"+l]=variable([d,4*d],1/Math.sqrt(d),"fc1"+l); m["fc1b"+l]=variable([4*d],0,"fc1b"+l,true);
    m["fc2"+l]=variable([4*d,d],1/Math.sqrt(4*d),"fc2"+l); m["fc2b"+l]=variable([d],0,"fc2b"+l,true);
  }
  const vars=Object.values(weights);
  function ln(x,g,b) { const mm=tf.moments(x,[-1],true); return x.sub(mm.mean).mul(tf.rsqrt(mm.variance.add(1e-5))).mul(g).add(b); }
  function forward(ids) {
    return tf.tidy(()=>{
      const shape=ids.shape, B=shape[0], T=shape[1];
      let x=tf.gather(m.emb,ids).add(m.pos.slice([0,0],[T,d]).expandDims(0));
      for(let l=0;l<cfg.nLayer;l++) {
        const a=ln(x,m["ln1g"+l],m["ln1b"+l]);
        const qkv=tf.matMul(a,m["qkv"+l]).add(m["qkvb"+l]);
        const q=qkv.slice([0,0,0],[B,T,d]).reshape([B,T,h,hd]).transpose([0,2,1,3]);
        const k=qkv.slice([0,0,d],[B,T,d]).reshape([B,T,h,hd]).transpose([0,2,1,3]);
        const v=qkv.slice([0,0,2*d],[B,T,d]).reshape([B,T,h,hd]).transpose([0,2,1,3]);
        const mask=tf.tensor2d(Array.from({length:T},(_,i)=>Array.from({length:T},(_,j)=>j<=i?0:-1e9)));
        const scores=tf.matMul(q,k,false,true).div(Math.sqrt(hd)).add(mask);
        const att=tf.softmax(scores,-1);
        const y=tf.matMul(att,v).transpose([0,2,1,3]).reshape([B,T,d]);
        x=x.add(tf.matMul(y,m["proj"+l]).add(m["projb"+l]));
        const z=ln(x,m["ln2g"+l],m["ln2b"+l]);
        const ff=tf.matMul(z,m["fc1"+l]).add(m["fc1b"+l]);
        const gelu=ff.mul(0.5).mul(tf.tanh(ff.add(ff.pow(tf.scalar(3)).mul(0.044715)).mul(Math.sqrt(2/Math.PI))).add(1));
        x=x.add(tf.matMul(gelu,m["fc2"+l]).add(m["fc2b"+l]));
      }
      return tf.matMul(ln(x,m.lnF_g,m.lnF_b),m.emb.transpose());
    });
  }
  return {forward,vars,vocabSize,cfg};
}
function batch() {
  const T=config.blockSize, B=config.batchSize, xs=[],ys=[];
  for(let b=0;b<B;b++) {
    const start=Math.floor(Math.random()*(tokenData.length-T-1));
    for(let t=0;t<T;t++){xs.push(tokenData[start+t]);ys.push(tokenData[start+t+1]);}
  }
  return [tf.tensor2d(xs,[B,T],"int32"),tf.tensor2d(ys,[B,T],"int32")];
}
async function initializeTraining() {
  if(texts.length===0) throw new Error("Сначала импортируй текстовый датасет.");
  tokenizer=trainBpe(texts,320,2);
  tokenData=[]; for(const t of texts) tokenData.push(...encode(t+"\n"));
  if(tokenData.length<=config.blockSize+1) throw new Error("Мало текста. Добавь больше данных или уменьши контекст.");
  model=buildModel(256+tokenizer.merges.length);
  optimizer=tf.train.adam(config.learningRate);
  trainStep=0;
  log("Токенизатор обучен: словарь "+(256+tokenizer.merges.length)+" токенов.");
  log("Модель создана с нуля: "+countParams().toLocaleString()+" параметров.");
  return model;
}
function countParams(){return Object.values(weights).reduce((s,v)=>s+v.size,0);}
async function oneStep() {
  const [x,y]=batch();
  const loss=optimizer.minimize(()=>{
    const logits=model.forward(x);
    const flat=logits.reshape([-1,model.vocabSize]);
    const labels=tf.oneHot(y.flatten(),model.vocabSize);
    return tf.neg(tf.sum(tf.logSoftmax(flat).mul(labels),-1)).mean();
  },true,model.vars);
  const val=(await loss.data())[0]; loss.dispose();x.dispose();y.dispose();trainStep++;
  return val;
}
async function runTraining() {
  if(training)return;
  if(!model) {model=await initializeTraining();}
  training=true; $("trainBtn").disabled=true;
  const target=Math.max(1,Math.min(100000,Number($("steps").value)||100));
  const started=Date.now();
  try {
    for(let i=0;i<target && training;i++) {
      const loss=await oneStep();
      if(i===0 || (i+1)%10===0 || i===target-1) {
        status("Обучение: "+(i+1)+"/"+target+" · loss "+loss.toFixed(4));
        log("step "+trainStep+" · loss "+loss.toFixed(4));
        await new Promise(r=>setTimeout(r,0));
      }
    }
    log("Обучение остановлено. Время: "+((Date.now()-started)/1000).toFixed(1)+" сек.");
  } catch(e) {log("Ошибка обучения: "+e.message);}
  training=false; $("trainBtn").disabled=false;
}
async function generate(prompt,maxTokens=100) {
  if(!model || !tokenizer) throw new Error("Сначала обучи или загрузи модель.");
  let ids=encode(prompt);
  for(let i=0;i<maxTokens;i++) {
    const ctx=ids.slice(-config.blockSize);
    while(ctx.length<config.blockSize)ctx.unshift(0);
    const input=tf.tensor2d(ctx,[1,config.blockSize],"int32");
    const logits=model.forward(input);
    const row=logits.slice([0,config.blockSize-1,0],[1,1,model.vocabSize]).reshape([model.vocabSize]);
    const distribution=tf.softmax(row);
    const probs=await distribution.data();
    distribution.dispose();input.dispose();logits.dispose();row.dispose();
    let best=0,bestP=-1; for(let j=0;j<probs.length;j++) if(probs[j]>bestP){bestP=probs[j];best=j;}
    ids.push(best);
    if(best===10)break;
  }
  return decode(ids).slice(prompt.length).trim();
}
async function saveCheckpoint() {
  if(!model) throw new Error("Нет модели для сохранения.");
  const params={}; for(const [k,v] of Object.entries(weights)) params[k]=Array.from(await v.data());
  const opt=[];
  if(optimizer) {
    const ow=await optimizer.getWeights();
    for(const item of ow) opt.push({name:item.name,shape:item.tensor.shape,data:Array.from(await item.tensor.data())});
    ow.forEach(x=>x.tensor.dispose());
  }
  const pack={format:"mini-ai-tfjs-v1",config,tokenizer,trainStep,params,optimizer:opt};
  const blob=new Blob([JSON.stringify(pack)],{type:"application/json"});
  const name="mini-ai-model.json";
  if(window.AndroidBridge && AndroidBridge.saveFile) {
    const b64=await blobToBase64(blob); AndroidBridge.saveFile(name,b64);
  } else {
    const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;a.click();URL.revokeObjectURL(a.href);
  }
  log("Экспорт модели подготовлен.");
}
function blobToBase64(blob){return new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(",")[1]);r.onerror=reject;r.readAsDataURL(blob);});}
async function loadCheckpoint(file) {
  const pack=JSON.parse(await file.text());
  if(pack.format!=="mini-ai-tfjs-v1")throw new Error("Неподдерживаемый формат модели.");
  config=pack.config;tokenizer=pack.tokenizer;model=buildModel(256+tokenizer.merges.length,config);
  for(const [k,a] of Object.entries(pack.params)) if(weights[k]) {
    const tensor=tf.tensor(a,weights[k].shape); weights[k].assign(tensor); tensor.dispose();
  }
  optimizer=tf.train.adam(config.learningRate);
  trainStep=pack.trainStep||0;
  if(pack.optimizer && pack.optimizer.length) {
    const ow=pack.optimizer.map(x=>({name:x.name,tensor:tf.tensor(x.data,x.shape)}));
    await optimizer.setWeights(ow);ow.forEach(x=>x.tensor.dispose());
  }
  model={...model};log("Модель загружена. Шаг обучения: "+trainStep);
}
$("dataset").addEventListener("change",async e=>{
  const files=Array.from(e.target.files||[]);texts=[];
  for(const f of files) texts.push(await f.text());
  if(tokenizer) {
    tokenData=[]; for(const t of texts) tokenData.push(...encode(t+"\\n"));
  }
  status("Загружено файлов: "+files.length);
  log("Датасет загружен: "+files.map(f=>f.name).join(", "));
});
$("modelFile").addEventListener("change",async e=>{
  const f=e.target.files[0];if(!f)return;
  try{await loadCheckpoint(f);status("Модель загружена");}catch(err){log("Ошибка загрузки: "+err.message);}
});
$("trainBtn").addEventListener("click",()=>runTraining().catch(e=>log("Ошибка: "+e.message)));
$("stopBtn").addEventListener("click",()=>{training=false;});
$("saveBtn").addEventListener("click",()=>saveCheckpoint().catch(e=>log(e.message)));
$("sendBtn").addEventListener("click",async()=>{
  const q=$("message").value.trim();if(!q)return;
  $("chat").textContent+="\nТы: "+q+"\nAI: ";
  $("message").value="";
  try{const a=await generate(q,Number($("newTokens").value)||80);$("chat").textContent+=a+"\n";}
  catch(e){$("chat").textContent+="Ошибка: "+e.message+"\n";}
  $("chat").scrollTop=$("chat").scrollHeight;
});
(async()=>{await tf.ready();try{await tf.setBackend("webgl");}catch(e){await tf.setBackend("cpu");}status("Движок готов · "+tf.getBackend());log("Mini AI локальная. Данные не отправляются на сервер.");})();
