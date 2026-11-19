// Submit only the user-provided image and the authorized current instructions.
// No old answer, run JSON, reference coordinate, dataset, or Stage file is read.
import {readFile} from 'node:fs/promises';
import {BASE_PROMPT} from '../web_demo/lib/case-guide.mjs';
import path from 'node:path';
const imagePath=process.argv.find(a=>a.startsWith('--image='))?.slice(8);
if(!imagePath)throw new Error('Usage: node scripts/rerun_web_case.mjs --image="/absolute/path/to/authorized-image.png" (sends the image to Codex and uses configured service quotas)');
const mime=({'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.webp':'image/webp'})[path.extname(imagePath).toLowerCase()];
if(!mime)throw new Error('Only PNG/JPEG/WebP input is supported');
const image=await readFile(imagePath);
const base=process.env.GEOAGENT_URL||'http://127.0.0.1:4318';
const response=await fetch(`${base}/api/runs`,{
  method:'POST',headers:{'Content-Type':'application/json','X-GeoAgent-Client':'web'},
  body:JSON.stringify({mode:'live',prompt:BASE_PROMPT,consent:true,useCaseGuide:true,
    skills:['visual-investigation','geo-verification','terrain-context'],image:{dataUrl:`data:${mime};base64,`+image.toString('base64')}})
});
console.log(response.status,await response.text());
