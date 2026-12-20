import {makeViewer} from './viewer.js';
import './backdrop.js';
const $=id=>document.getElementById(id);
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const names={'asset.glb':'GLB','asset.blend':'Blender','Mixer.obj':'Mixer OBJ','Unreal.fbx':'FBX',
  'render.png':'PNG','AmbientOcclusion.png':'AO','shape.reference.png':'Reference','report.json':'JSON'};
let mode='text', current, viewer, info, busy=false;
try {viewer=makeViewer($('viewport'))}
catch {document.querySelector('.toolbar').hidden=true;$('guide').textContent='WebGL unavailable · Render view'}
async function api(url,options){
  const res=await fetch('/api/'+url,options), data=await res.json();
  if(!res.ok)throw Error(data.error||'Request failed');
  return data;
}
function message(text='',loading=false){
  $('message').hidden=!text;$('message').textContent=text;$('message').classList.toggle('busy',loading);
}
function route(){
  const edit=mode==='edit',image=mode==='image',live=mode==='live';
  $('reuseRow').hidden=!edit;
  $('fileRow').hidden=mode==='text'||live||(edit&&$('reuse').checked);
  $('input').accept=edit?'.glb':'.png,.jpg,.jpeg';
  $('examples').hidden=mode!=='text';
  $('liveExamples').hidden=!live;
  $('engineRows').hidden=live;
  $('livePanel').hidden=!live;
  $('mixerDetails').hidden=live;
  $('buildDetails').hidden=live;
  $('actionBar').hidden=live;
  if(live){refreshLive();return;}
  $('route').options[0].textContent=edit?'Blender · GLB edit':image?'Blender · Image relief':'Blender · Procedural';
  const ai=info?.ai&&!edit&&(image||info.text_model);
  $('route').options[1].disabled=!ai;
  $('route').options[1].textContent='Hunyuan3D 2.1'+(ai?'': ' · Unavailable');
  if(!ai)$('route').value='cpu';
  const shape=$('route').value==='ai';
  $('stepsRow').hidden=!shape;
  $('hint').textContent=shape?(image?'Image controls shape. The prompt edits the result, e.g. “blue smooth rotate 20”.':'Text → reference image → Hunyuan shape.'):
    edit?'Try “smooth bevel 0.01” or “blue rotate 45”. A color replaces the existing finish.':
    image?'Image brightness becomes relief depth. Use the prompt for a color.':
    'Choose a preset or type desk, sphere or cube. Add a color and “wave” for robots.';
}
$('tabs').onclick=e=>{
  if(!e.target.dataset.mode)return;
  const previous=mode;
  mode=e.target.dataset.mode;
  if(mode==='edit'&&previous!=='edit')$('prompt').value='';
  if(mode==='live'&&previous!=='live')$('prompt').value='Create a detailed sci-fi crate, setup studio lighting, hero camera';
  if(mode==='text'&&!$('prompt').value)$('prompt').value='A red robot waving';
  for(const b of $('tabs').children)b.classList.toggle('on',b===e.target);
  $('input').value='';$('reuse').checked=mode==='edit'&&!!current;route();
};
$('examples').onclick=e=>{if(e.target.tagName==='BUTTON')$('prompt').value='A red '+e.target.textContent.toLowerCase()};
$('liveExamples').onclick=e=>{
  if(e.target.tagName!=='BUTTON')return;
  const presets={
    'Sci-Fi Crate':'Create a detailed sci-fi crate, setup studio lighting, hero camera',
    'Military Tank':'Build a military tank, cyberpunk red blue lighting, hero camera, turntable 120 frames',
    'Boxcutter Vents':'Cut 3 vents on front with boxcutter, hard ops sharpen width 0.02',
    'Cyberpunk Light + Cam':'Setup cyberpunk red blue lighting, hero camera',
    'Turntable + Rig':'Add spine armature rig, animate turntable 120 frames'
  };
  $('prompt').value=presets[e.target.textContent]||e.target.textContent;
};
async function refreshLive(){
  try{
    const s=await api('live/status');
    $('liveState').textContent=s.connected?`Live: Blender ${s.ping?.blender_version||''}`:'Live Bridge: Offline';
    $('liveState').classList.toggle('ok',!!s.connected);
    const hops=s.ping?.hops_available?'HOps✓':'HOps—', bc=s.ping?.boxcutter_available?'BC✓':'BC—';
    $('liveAddons').textContent=`${hops} · ${bc}`;
    $('liveAddons').classList.toggle('ok',!!(s.ping?.hops_available||s.ping?.boxcutter_available));
    $('liveSendCurrent').disabled=!current?.id;
    return s;
  }catch{return null}
}
async function syncLiveViewport(){
  const r=await api('live/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  $('fallback').hidden=true;
  $('title').textContent='Live Blender Scene';
  $('stats').textContent=r.scene.mesh_totals.triangles.toLocaleString()+' tris · '+(r.scene.object_counts.MESH||0)+' meshes';
  if(viewer)await viewer.load(r.url);
}
async function buildLivePayload(){
  const ref=$('liveRefImage').files[0];
  return {
    prompt:$('prompt').value,
    ref_image:ref?await read(ref):null,
    place_reference_plane:$('liveRefPlane').checked,
    llm_url:$('llmUrl').value,
    ollama_model:$('ollamaModel').value,
    llm_api_key:$('llmKey').value,
    confirm_destructive:$('confirmDestructive').checked,
    fallback_headless:true
  };
}
$('liveLaunch').onclick=async()=>{
  try{message('Launching Blender 5.1 with Live Bridge…',true);const r=await api('live/launch',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});message(r.status==='already_running'?'Connected to Blender 5.1 Live Bridge.':'Blender launched — wait a few seconds then click Sync 3D.');await refreshLive();}
  catch(e){message(e.message)}
};
$('livePlan').onclick=async()=>{
  try{const p=await api('live/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(await buildLivePayload())});$('livePlanOut').hidden=false;$('livePlanOut').textContent=JSON.stringify(p.operations,null,2);message(`Planned ${p.operations.length} step(s) via ${p.planner}.`);}
  catch(e){message(e.message)}
};
$('liveRun').onclick=async()=>{
  try{message('Executing in Live Blender…',true);const r=await api('live/execute',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(await buildLivePayload())});$('livePlanOut').hidden=false;$('livePlanOut').textContent=JSON.stringify(r.execution.results||r.execution,null,2);if(r.mode==='live'){try{await syncLiveViewport()}catch{}}message(`Executed via ${r.mode}.`);await refreshLive();}
  catch(e){message(e.message)}
};
$('liveUndo').onclick=async()=>{
  try{await api('live/execute',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({operations:[{action:'undo_step',params:{steps:1}}]})});try{await syncLiveViewport()}catch{}message('Undid last Blender operation.');await refreshLive();}
  catch(e){message(e.message)}
};
$('liveRefresh').onclick=async()=>{
  try{message('Syncing 3D viewport from Blender…',true);await syncLiveViewport();message();await refreshLive();}
  catch(e){message(e.message)}
};
$('liveRender').onclick=async()=>{
  try{message('Rendering preview in Blender…',true);const r=await api('live/render',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({engine:'AUTO',resolution:768,samples:16})});$('fallback').src=r.url;$('fallback').hidden=false;message(`Rendered via ${r.render.engine}.`);}
  catch(e){message(e.message)}
};
$('liveCaptureBtn').onclick=async()=>{
  try{message('Capturing Blender viewport…',true);const r=await api('live/capture',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({view:$('visionView').value,resolution:512})});$('fallback').src=r.url;$('fallback').hidden=false;message(`Captured viewport (${r.capture.method||'opengl'}).`);}
  catch(e){message(e.message)}
};
function renderVisionFeed(state){
  $('visionBadge').textContent=`${state.status} · ${state.step}/${state.max_iterations}`;
  $('visionBadge').classList.toggle('ok',state.status==='completed'||state.status==='completed_no_vlm');
  const feed=$('visionFeed');
  feed.hidden=!state.iterations?.length;
  feed.replaceChildren(...(state.iterations||[]).map(it=>{
    const card=document.createElement('div');card.className='vStep';
    const b=document.createElement('b');b.textContent=`Step ${it.step} (${it.operations.length} ops): `;
    card.append(b,document.createTextNode(it.critique||'Executed.'));
    return card;
  }));
  if(state.latest_viewport_url){
    $('fallback').src=state.latest_viewport_url+'?t='+Date.now();
    $('fallback').hidden=false;
  }
}
$('liveVisionStart').onclick=async()=>{
  try{
    const base=await buildLivePayload();
    base.max_iterations=Number($('visionSteps').value||3);
    base.view=$('visionView').value;
    $('liveVisionStart').disabled=true;$('liveVisionStop').disabled=false;
    message('Starting Blender Viewport Vision Loop…',true);
    let state=await api('live/vision/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(base)});
    renderVisionFeed(state);
    while(state.status==='running'||state.status==='stopping'){
      await sleep(750);
      state=await api('live/vision/'+state.id);
      renderVisionFeed(state);
    }
    if(state.status==='failed')throw Error(state.error||'Vision loop failed');
    $('livePlanOut').hidden=false;$('livePlanOut').textContent=JSON.stringify(state.iterations,null,2);
    message(`Vision loop finished (${state.status}).`);
    await refreshLive();
  }catch(e){message(e.message)}
  finally{$('liveVisionStart').disabled=false;$('liveVisionStop').disabled=true}
};
$('liveVisionStop').onclick=async()=>{
  try{await api('live/vision/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});message('Stopping Vision Loop after current step…');}
  catch(e){message(e.message)}
};
async function sendModelToLiveBlender(payload){
  message('Importing 3D model into Live Blender…',true);
  const r=await api('live/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  $('livePlanOut').hidden=false;$('livePlanOut').textContent=JSON.stringify(r.import,null,2);
  try{await syncLiveViewport()}catch{}
  message(`Imported into Blender (active: ${r.import.active_object||'mesh'}).`);
  await refreshLive();
}
$('liveImportBtn').onclick=async()=>{
  try{
    const file=$('liveImportFile').files[0];
    if(!file)throw Error('Choose a .glb, .gltf, .obj, or .fbx file first.');
    if(file.size>52*1024**2)throw Error('File exceeds 52 MB Studio limit.');
    const clearFirst=$('liveClearFirst').checked;
    await sendModelToLiveBlender({file:await read(file),clear_first:clearFirst,confirm_destructive:clearFirst});
  }catch(e){message(e.message)}
};
$('liveSendCurrent').onclick=async()=>{
  try{
    if(!current?.id)throw Error('Generate or open a Studio asset first.');
    const clearFirst=$('liveClearFirst').checked;
    await sendModelToLiveBlender({job_id:current.id,clear_first:clearFirst,confirm_destructive:clearFirst});
  }catch(e){message(e.message)}
};
$('route').onchange=$('reuse').onchange=route;
function link(name,id,label){
  const a=document.createElement('a');a.href='/files/'+id+'/'+name;a.download=name;a.textContent=label;
  return a;
}
async function show(job){
  const report=job.report;
  if(!report)throw Error(job.error||'Asset unavailable');
  current=job;
  $('title').textContent=({robot:'Orbit • Robot',glb:'Imported asset',blend:'Blender project'})[report.kind]||
    report.kind[0].toUpperCase()+report.kind.slice(1);
  $('stats').textContent=report.mesh_totals.triangles.toLocaleString()+' tris · '+report.object_counts.MESH+' meshes';
  $('inspect').disabled=false;
  $('exports').replaceChildren(...job.files.filter(n=>names[n]&&n!=='report.json').map(n=>link(n,job.id,names[n])));
  const url='/files/'+job.id+'/';
  $('bundle').href=url+'bundle.zip';$('bundle').hidden=false;$('play').hidden=true;
  $('fallback').hidden=true;
  if(viewer){
    try {
      $('play').hidden=!await viewer.load(url+'asset.glb');$('play').textContent='Play';
      message();return;
    }catch{message('Preview unavailable. Download the GLB to inspect it.')}
  }
  if(job.files.includes('render.png')){
    $('fallback').src=url+'render.png';$('fallback').hidden=false;message();
  }else message('Enable PNG rendering to preview without WebGL.');
}
for(const id of ['wire','spin','reset'])$(id).onclick=()=>$(id).classList.toggle('on',!!viewer[id]());
$('play').onclick=()=>$('play').textContent=viewer.play()?'Pause':'Play';
function line(text){
  const p=document.createElement('p');p.textContent=text;$('content').append(p);
}
function panel(title){$('content').replaceChildren();$('panelTitle').textContent=title;$('panel').showModal()}
$('close').onclick=$('workspace').onclick=()=>$('panel').close();
$('inspect').onclick=()=>{
  panel('Scene inspection');
  const r=current.report,a=r.animation;
  line('Blender '+r.blender_version+' · '+r.mesh_totals.vertices.toLocaleString()+' vertices');
  line(a.bones+' bones · '+a.actions+' actions · '+a.unweighted_vertices+' unweighted vertices');
  if(!Object.keys(r.issue_counts).length)line('No issues flagged by the mesh audit.');
  for(const [issue,n] of Object.entries(r.issue_counts))line(n+' × '+issue.replaceAll('_',' ')+' — '+r.recommendations[issue]);
  line('Mixer maps · '+(r.maps.join(', ')||'None'));
  for(const warning of r.texture_warnings||[])line(warning);
  $('content').append(link('report.json',current.id,'Download full scene report'));
};
$('history').onclick=async()=>{
  panel('Local library');
  const list=(await api('status')).history;
  if(!list.length)line('Your finished assets will appear here.');
  for(const id of list){
    const row=document.createElement('button');row.textContent=id;
    row.onclick=async()=>{$('panel').close();try{await show(await api('job/'+id))}catch(e){message(e.message)}};
    $('content').append(row);
    api('job/'+id).then(j=>{row.textContent=j.report.kind+' · '+j.report.mesh_totals.triangles.toLocaleString()+' tris · '+id.slice(0,6)});
  }
};
function read(file){
  return new Promise((resolve,reject)=>{
    const r=new FileReader();r.onerror=()=>reject(Error('Could not read file'));
    r.onload=()=>resolve({name:file.name,data:r.result.split(',')[1]});r.readAsDataURL(file);
  });
}
async function generate(data){
  busy=true;$('generate').disabled=true;$('history').disabled=true;
  message('Starting Blender…',true);
  try{
    const {id}=await api('jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    for(;;){
      await sleep(700);
      const job=await api('job/'+id);
      if(job.state==='Failed')throw Error(job.error);
      if(job.state==='Ready'){await show(job);break}
      message(job.state+'…',true);
    }
  }catch(e){message(e.message)}
  finally{busy=false;$('generate').disabled=false;$('history').disabled=false}
}
$('controls').onsubmit=async e=>{
  e.preventDefault();if(busy)return;
  try{
    const reuse=mode==='edit'&&$('reuse').checked&&current?.id;
    const file=mode!=='text'&&!reuse?$('input').files[0]:null;
    if(mode!=='text'&&!reuse&&!file)throw Error('Choose an input file first.');
    const maps=[...$('maps').files];
    if(maps.reduce((a,f)=>a+f.size,file?.size||0)>52*1024**2)throw Error('Use the CLI for uploads above 52 MB.');
    const data={prompt:$('prompt').value,
      ai:$('route').value==='ai',file:file?await read(file):null,reuse,pack:$('pack').value,maps:await Promise.all(maps.map(read))};
    for(const k of ['scale','turn','steps'])data[k]=Number($(k).value);
    for(const k of ['unwrap','bake','render','animate'])data[k]=$(k).checked;
    await generate(data);
  }catch(err){message(err.message)}
};
try{
  info=await api('status');
  $('engine').textContent=info.blender?'Blender ready':'Blender offline';
  $('engine').classList.toggle('online',info.blender);
  $('gpu').textContent=info.gpu.gpu?info.gpu.gpu+' · '+info.gpu.free_gib+' GiB free':'CPU mode · CUDA offline';
  for(const name of info.packs)$('pack').add(new Option(name,name));
  route();
  if(info.history.length)await show(await api('job/'+info.history[0]));
  else message('Generate an asset to start the preview.');
  if(!info.blender)$('generate').disabled=true;
}catch(e){message(e.message)}
