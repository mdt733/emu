// Browser diagnostic only, calibrated to H40 V4 nominal 4.963664 N.
const clip=v=>Math.max(0,Math.min(1,v));
export function bridgeForce(age,x,vx,command,up,forward,bw=4.9636643886){
  const envelope=clip(Math.min(age/25,(200-age)/50))*clip(Math.min((x-.70)/.12,(1.18-x)/.10));
  return [.20*bw*envelope*clip(forward)*clip((command-vx)/Math.max(command,.10)),.50*bw*envelope*clip(up)];
}
export function previewQuery(search){
  const q=new URLSearchParams(search);
  if(!q.has('height')||!q.has('student'))return null;
  const student=q.get('student'),height=Number(q.get('height')),up=Number(q.get('up')),forward=Number(q.get('forward'));
  if(!/^[A-Za-z0-9_-]{1,80}$/.test(student)||!Number.isFinite(height)||height<0||height>100||
     ![up,forward].every(x=>Number.isFinite(x)&&x>=0&&x<=1))throw Error('Invalid Studio preview');
  return {student,height,up,forward,sweep:q.get('sweep')==='1',nonce:q.get('nonce')||''};
}

export function sweepCases(){
  const cases=[];
  for(let height=0;height<=100;height+=10)
    for(const speed of [.10,.16,.25])
      for(const supported of [false,true])
        cases.push({height,speed,supported,up:supported?1:0,forward:supported?1:0});
  return cases;
}
export function bridgeVerdict(state,good,fallen){
  if(state.result)return state.result;
  state.age++;
  state.streak=good?state.streak+1:0;
  if(state.streak>=5)state.traversed=true;
  if(fallen)state.result='fall';
  else if(state.age>=350)state.result=state.traversed?'mission':'timeout';
  return state.result;
}
