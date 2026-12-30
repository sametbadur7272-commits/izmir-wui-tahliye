// Altlık: arazi örtüsü, kabartma, eş yükselti ve ağaç simgeleri. Her ölçekte ekranda çizilir, büyütülmüş resim değildir.
function altlikKur(map,pane){
 const cv=document.createElement('canvas'),gl=cv.getContext('webgl2',{preserveDrawingBuffer:true,antialias:false,premultipliedAlpha:true});if(!gl||gl.getParameter(gl.MAX_TEXTURE_SIZE)<4500)return null;
 const K=Math.PI*6378137,my=la=>Math.log(Math.tan(Math.PI/4+la*Math.PI/360))/Math.PI*K,mx=lo=>lo/180*K;
 const VS=`#version 300 es
in vec2 a;void main(){gl_Position=vec4(a,0.,1.);}`;
 const FS=`#version 300 es
precision highp float;precision highp int;precision highp sampler2D;
uniform sampler2D C,E;uniform vec2 o,cb,eb;uniform float px,k,z,H;out vec4 R; // o: karonun sol altı (veri karosunun köşesine göre, web metre); cb,eb: hücre boyu; px: piksel; k: yer metresi / web metresi
int sf(ivec2 q){ivec2 n=textureSize(C,0);q=clamp(q,ivec2(0),n-1);return int(texelFetch(C,ivec2(q.x,n.y-1-q.y),0).r*255./50.+.5);}
float yk(ivec2 q){ivec2 n=textureSize(E,0);q=clamp(q,ivec2(0),n-1);vec2 v=texelFetch(E,ivec2(q.x,n.y-1-q.y),0).rg*255.;return (floor(v.x+.5)*256.+floor(v.y+.5))*.5-50.;}
vec4 bs(float t){float s=1.-t;return vec4(s*s*s,3.*t*t*t-6.*t*t+4.,3.*s*s*s-6.*s*s+4.,t*t*t)/6.;}
vec4 db(float t){float s=1.-t;return vec4(-s*s,3.*t*t-4.*t,-3.*s*s+4.*s,t*t)/2.;}
vec3 yuzey(vec2 p){vec2 q=p/eb+1.5,f=fract(q);ivec2 i=ivec2(floor(q));vec4 a=bs(f.x),b=bs(f.y),c=db(f.x),d=db(f.y);vec3 r=vec3(0.);for(int y=0;y<4;y++)for(int x=0;x<4;x++){float h=yk(i+ivec2(x-1,y-1));r+=h*vec3(a[x]*b[y],c[x]*b[y],a[x]*d[y]);}return vec3(r.x,r.yz/(eb*k));}
float has(vec2 p){p=fract(p*vec2(.1031,.1030));p+=dot(p,p.yx+33.33);return fract((p.x+p.y)*p.x);}
void main(){vec2 p=o+gl_FragCoord.xy*px;
 vec2 n=vec2(textureSize(C,0))*cb;if(p.x<0.||p.y<0.||p.x>=n.x||p.y>=n.y)discard;
 // sınıf ağırlıkları: 5x5 komşulukta yumuşatılıp keskinleştirilir
 float ad=max(1.,px/cb.x*.8);vec2 q=p/cb-.5;ivec2 i=ivec2(floor(q+.5));vec2 f=q-vec2(i);float w[5];for(int j=0;j<5;j++)w[j]=1e-6;
 for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){vec2 d=vec2(x,y)-f/ad;w[sf(i+ivec2(vec2(x,y)*ad))]+=exp(-dot(d,d)*.62);}
 float t=0.;for(int j=0;j<5;j++)t+=w[j];float kes=clamp(2.2*cb.x/(px*1.3),3.,34.),T=0.,g[5];for(int j=0;j<5;j++){g[j]=pow(w[j]/t,kes);T+=g[j];}for(int j=0;j<5;j++)g[j]/=T;
 float yakin=smoothstep(12.5,15.,z);
 vec3 acik=vec3(.968,.949,.886),orm=mix(vec3(.700,.808,.620),vec3(.752,.843,.672),yakin),yap=vec3(.925,.902,.866),su=vec3(.667,.808,.886),cal=vec3(.862,.890,.745);
 vec3 c=acik*g[0]+orm*g[1]+yap*g[2]+su*g[3]+cal*g[4];
 vec3 h=yuzey(p);float kara=1.-g[3];
 float ab=mix(1.7,1.25,yakin);vec3 N=normalize(vec3(-h.yz*ab,1.)),L=normalize(vec3(-.62,.62,.95));float s=dot(N,L)/L.z;
 c*=mix(1.,clamp(.30+.70*s,.55,1.10),kara*mix(.95,.62,yakin));
 // orman kenarı ince çizgi
 float wt=w[1]/t,gw=max(fwidth(wt),1e-5);c=mix(c,vec3(.45,.60,.38),(1.-smoothstep(.4,1.3,abs(wt-.5)/gw))*.55*yakin*kara);
 // ağaç simgeleri
 float ym=px*k,op=1.-smoothstep(2.4,5.2,ym);
 if(op>0.){float hc=15.;vec2 u=p*k,b=floor(u/hc);float gol=0.,tac=0.,isik=0.;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 e=b+vec2(x,y);float r1=has(e+.5),r2=has(e.yx+7.3),r3=has(e+19.1);vec2 m=(e+.5+(vec2(r1,r2)-.5)*.72)*hc;int kl=sf(ivec2(floor(m/k/cb)));if(!(kl==1&&r3<.80||kl==4&&r3<.34))continue;float r=kl==1?mix(3.,5.2,has(e+3.7)):2.1;vec2 d=u-m;gol=max(gol,1.-smoothstep(r-ym,r+ym*.6,length(d-vec2(.34,-.34)*r)));float ic=1.-smoothstep(r-ym,r+ym*.4,length(d));if(ic>tac){tac=ic;isik=clamp(.5+dot(d,vec2(-.7,.7))/r*.5,0.,1.);}}
  c=mix(c,c*vec3(.70,.76,.68),gol*.65*op);c=mix(c,mix(vec3(.452,.600,.372),vec3(.655,.780,.545),isik),tac*.92*op);}
 // eş yükselti eğrileri
 float ar=z>=15.5?10.:z>=13.5?20.:z>=12.?50.:100.;float eg=length(h.yz)*ym+1e-4,v=h.x/ar,m=abs(fract(v+.5)-.5)*ar/eg;float an=mod(floor(v+.5),5.)<.5?1.:0.;float kl=(1.-smoothstep(mix(.35,.75,an)*H,mix(1.05,1.6,an)*H,m))*mix(.30,.52,an)*smoothstep(.004,.02,length(h.yz))*kara*(1.-g[2]*.6);
 c=mix(c,vec3(.60,.47,.30),kl);
 c=mix(c,vec3(.36,.58,.72),(1.-smoothstep(.5,1.5,abs(w[3]/t-.5)/max(fwidth(w[3]/t),1e-5)))*.7);
 R=vec4(c,1.);}`;
 const sh=(t,s)=>{const q=gl.createShader(t);gl.shaderSource(q,s);gl.compileShader(q);if(!gl.getShaderParameter(q,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(q));return q};
 const P=gl.createProgram();try{gl.attachShader(P,sh(gl.VERTEX_SHADER,VS));gl.attachShader(P,sh(gl.FRAGMENT_SHADER,FS));gl.linkProgram(P);if(!gl.getProgramParameter(P,gl.LINK_STATUS))throw 0}catch(e){console.warn('altlık',e);return null}
 gl.useProgram(P);const U={};for(const n of['C','E','o','cb','eb','px','k','z','H'])U[n]=gl.getUniformLocation(P,n);gl.uniform1i(U.C,0);gl.uniform1i(U.E,1);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.bindAttribLocation(P,0,'a');gl.vertexAttribPointer(gl.getAttribLocation(P,'a'),2,gl.FLOAT,false,0,0);
 const veri=new Map();
 const resim=async(y)=>{const r=await fetch(y);if(!r.ok)throw 0;return createImageBitmap(await r.blob(),{premultiplyAlpha:'none',colorSpaceConversion:'none'})};
 const doku=b=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,b);for(const[a,v]of[[gl.TEXTURE_MIN_FILTER,gl.NEAREST],[gl.TEXTURE_MAG_FILTER,gl.NEAREST],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,a,v);return t};
 function al(ad){let v=veri.get(ad);if(v){veri.delete(ad);veri.set(ad,v);return v.s}
  v={};v.s=Promise.all([resim('c/'+ad+'.png'),resim('e/'+ad+'.png')]).then(([c,e])=>{const[la,lo]=ad.split('_').map(Number);Object.assign(v,{x:mx(lo/2),y:my(la/2),x1:mx(lo/2+.5),y1:my(la/2+.5),c:doku(c),e:doku(e),cw:c.width,ch:c.height,ew:e.width-4,eh:e.height-4});c.close();e.close();return v}).catch(()=>{veri.delete(ad);return null});
  veri.set(ad,v);if(veri.size>14){const[k,q]=veri.entries().next().value;q.s.then(()=>{if(q.c){gl.deleteTexture(q.c);gl.deleteTexture(q.e)}});veri.delete(k)}return v.s}
 let var_=null;
 const L_=L.GridLayer.extend({createTile(c,bitti){const t=document.createElement('canvas'),kk=devicePixelRatio>1?2:1,N=256*kk;t.width=t.height=N;
  const b=2*K/2**c.z,X=-K+c.x*b,Y=K-(c.y+1)*b,la=y=>Math.atan(Math.sinh(y/K*Math.PI))*180/Math.PI,ls=[];
  for(let a=Math.floor(la(Y+1)*2);a<=Math.floor(la(Y+b-1)*2);a++)for(let o=Math.floor((X+1)/K*360);o<=Math.floor((X+b-1)/K*360);o++)if(var_.has(a+'_'+o))ls.push(a+'_'+o);
  Promise.all(ls.map(al)).then(V=>{V=V.filter(Boolean);if(V.length){cv.width!==N&&(cv.width=cv.height=N);gl.viewport(0,0,N,N);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
   for(const v of V){if(!v.c)continue;gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,v.c);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,v.e);
    gl.uniform2f(U.o,X-v.x,Y-v.y);gl.uniform2f(U.cb,(v.x1-v.x)/v.cw,(v.y1-v.y)/v.ch);gl.uniform2f(U.eb,(v.x1-v.x)/v.ew,(v.y1-v.y)/v.eh);gl.uniform1f(U.px,b/N);gl.uniform1f(U.k,Math.cos(la(Y+b/2)*Math.PI/180));gl.uniform1f(U.z,c.z);gl.uniform1f(U.H,kk);gl.drawArrays(gl.TRIANGLES,0,3)}
   t.getContext('2d').drawImage(cv,0,0)}bitti(null,t)});return t}});
 return{ekle(adlar){var_=new Set(adlar);return new L_({pane,minZoom:11,maxZoom:18,updateWhenZooming:false,keepBuffer:1})}};
}
