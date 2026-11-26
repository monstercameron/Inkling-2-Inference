const fs=require('fs');const {JSDOM}=require('jsdom');const {indexedDB}=require('fake-indexeddb');
const root=require('path').join(__dirname,'..','web')+require('path').sep;const dom=new JSDOM(fs.readFileSync(root+'index.html','utf8'),{url:'http://127.0.0.1:8297/',runScripts:'outside-only'});const w=dom.window;
Object.defineProperty(w,'indexedDB',{value:indexedDB});w.TextDecoder=TextDecoder;w.TextEncoder=TextEncoder;const requests=[];let count=0;
const settings={load:{model_path:'m',projector_path:'v',context_length:32768,gpu_memory_fraction:.9},generation:{temperature:1,top_p:1,max_tokens:4096,reasoning_effort:'high',context_compaction:true,compaction_threshold:.8,compaction_keep_turns:3}};
const toolNames=['browser_open','browser_dom'];
w.fetch=async(url,options={})=>{
 if(url==='/api/status')return{ok:true,json:async()=>({state:'loaded',settings,gpu_memory:null,last_generation:null})};
 if(url==='/api/browser/tools')return{ok:true,json:async()=>({tools:toolNames.map(name=>({type:'function',function:{name,parameters:{type:'object'}}}))})};
 if(url==='/api/browser/action'){let body=JSON.parse(options.body);requests.push(body);return{ok:true,json:async()=>body.name==='browser_open'?{title:'Example',url:'https://example.com'}:{text:'Welcome',html:'<h1>Welcome</h1>'}}}
 if(url==='/v1/chat/completions'){
  let body=JSON.parse(options.body);requests.push(body);let payload;
  if(count<2){let name=toolNames[count];let args=count===0?'{"url":"https://example.com"}':'{}';payload={choices:[{delta:{tool_calls:[{index:0,id:'call_'+count,type:'function',function:{name,arguments:args}}]}}]};count++}
  else payload={choices:[{delta:{content:'The page says Welcome.'}}]};
  let sent=false;return{ok:true,body:{getReader:()=>({read:async()=>sent?{done:true}:{done:(sent=true)&&false,value:new TextEncoder().encode('data: '+JSON.stringify(payload)+'\n\ndata: [DONE]\n\n')}})}};
 }
 throw Error('Unexpected request '+url)
};
w.eval(fs.readFileSync(root+'app.js','utf8'));const wait=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{await wait(80);w.document.querySelector('#browser-enabled').checked=true;w.document.querySelector('#prompt').value='Open a page';w.document.querySelector('#composer').dispatchEvent(new w.Event('submit',{bubbles:true,cancelable:true}));await wait(300);let modelCalls=requests.filter(x=>x.model);let actions=requests.filter(x=>x.name);if(actions.length!==2||actions[0].name!=='browser_open'||actions[1].name!=='browser_dom')throw Error('browser tools not executed in order');if(modelCalls.length!==3||!modelCalls[2].messages.some(m=>m.role==='tool'&&m.content.includes('Welcome')))throw Error('tool results not returned to model');if(!w.document.querySelector('#messages').textContent.includes('The page says Welcome.'))throw Error('final answer missing');console.log('chat browser tool loop and tool history passed');w.close()})().catch(e=>{console.error(e);w.close();process.exitCode=1});
