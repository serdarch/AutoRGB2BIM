const frame=document.querySelector('#scene');
const choices=[...document.querySelectorAll('button[data-view]')];
let release, current='reconstruction', request=0;
function fileURL(name){
  const rel=release?.gallery?.[name];
  if(!rel || !release.repo_id || !/^[a-f0-9]{40}$/.test(release.revision)) return null;
  const parts=[...release.prefix.split('/'),...rel.split('/')];
  return 'https://huggingface.co/datasets/'+release.repo_id+'/resolve/'+release.revision+'/'+parts.map(encodeURIComponent).join('/');
}
async function show(view){
  const serial=++request;
  current=view;
  choices.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===view)));
  document.querySelector('#help').textContent=view==='low-lod'?'Orbit the final low-LOD IFC to inspect its walls, slab and openings.':'Drag to orbit. Scroll to zoom. Use the layer selector to switch between RGB points and IFC geometry.';
  const local='media/'+view+'.html';
  frame.removeAttribute('srcdoc');frame.src=local;
  frame.title=view==='low-lod'?'Interactive low-LOD IFC':'Interactive RGB and enriched IFC reconstruction';
  document.querySelector('#full').href=local;
  const url=fileURL(view+'.html');
  if(!url)return;
  try{
    const response=await fetch(url);if(!response.ok)return;
    const page=await response.text();
    if(serial===request && page.includes('id="scene"') && page.includes('<canvas'))frame.srcdoc=page;
  }catch{/* The packaged viewer already displays the same released scene. */}
}
choices.forEach(b=>b.addEventListener('click',()=>show(b.dataset.view)));
if(location.protocol!=='file:')fetch('release.json').then(r=>r.json()).then(config=>{
  if(!config.results || config.results.private)return;
  release=config.results;
  const dataset=document.querySelector('#dataset');
  dataset.href='https://huggingface.co/datasets/'+release.repo_id+'/tree/'+release.revision;dataset.hidden=false;
  const orbit=fileURL('reconstruction-gsplat.gif');
  if(orbit){const img=document.querySelector('#orbit');img.onerror=()=>{img.onerror=null;img.src='media/reconstruction-gsplat.gif'};img.src=orbit}
  show(current);
}).catch(()=>{});
