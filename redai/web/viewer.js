import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

export function makeViewer(container) {
  const world=new T.Scene(), camera=new T.PerspectiveCamera(35,1,.01,100);
  const renderer=new T.WebGLRenderer({antialias:true,alpha:true,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
  renderer.toneMapping=T.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.18;
  container.append(renderer.domElement);
  const room=new RoomEnvironment(), pmrem=new T.PMREMGenerator(renderer);
  world.environment=pmrem.fromScene(room,.04).texture;
  room.dispose();pmrem.dispose();
  world.environmentIntensity=.7;
  const sun=new T.DirectionalLight(0xfff5ea,2.2), rim=new T.DirectionalLight(0xff454d,3.7);
  sun.position.set(5,8,6);rim.position.set(-3,4,-5);world.add(sun,rim);
  const controls=new OrbitControls(camera,renderer.domElement);
  controls.enablePan=false; controls.minDistance=1.3;controls.maxDistance=15;
  controls.autoRotateSpeed=1.8;
  const shadow=new T.Mesh(new T.PlaneGeometry(3.5,2.3),new T.ShaderMaterial({
    transparent:true,depthWrite:false,
    vertexShader:'varying vec2 u; void main(){u=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
    fragmentShader:'varying vec2 u;void main(){gl_FragColor=vec4(0.,.005,.015,.68*(1.-smoothstep(.01,.49,length(u-.5))));}'
  }));
  shadow.rotation.x=-Math.PI/2;world.add(shadow);
  let asset,mixer,playing=false,wire=false,last=0,frame,serial=0;
  function render(){renderer.render(world,camera)}
  function animate(now) {
    frame=null;
    const dt=Math.min(.05,(now-last)/1000);last=now;
    if(playing && mixer)mixer.update(dt);
    if(controls.autoRotate)controls.update(dt);
    render();
    if(playing || controls.autoRotate)start();
  }
  function start(){if(!frame)frame=requestAnimationFrame(animate)}
  function reset(){
    controls.target.set(0,1.15,0);
    camera.position.set(2.15,2.4,4.55).sub(controls.target)
      .multiplyScalar(Math.max(1,1/camera.aspect)).add(controls.target);
    controls.update();render();
  }
  controls.addEventListener('change',render);
  new ResizeObserver(()=>{
    const {clientWidth:w,clientHeight:h}=container;
    if(w&&h){renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();reset()}
  }).observe(container);
  const loader=new GLTFLoader();
  const materials=(root,fn)=>root.traverse(obj=>{
    if(obj.isMesh)for(const m of [].concat(obj.material))fn(m);
  });
  function dispose(root){
    root.traverse(obj=>{obj.geometry?.dispose();obj.skeleton?.dispose()});
    materials(root,m=>{Object.values(m).forEach(v=>{if(v?.isTexture)v.dispose()});m.dispose()});
  }
  return {
    reset,
    spin(){controls.autoRotate=!controls.autoRotate;start();return controls.autoRotate},
    wire(){wire=!wire;if(asset)materials(asset,m=>m.wireframe=wire);render();return wire},
    play(){playing=!playing;start();return playing},
    async load(url){
      const ticket=++serial;
      const file=await loader.loadAsync(url);
      if(ticket!==serial){dispose(file.scene);return false}
      if(asset){world.remove(asset);dispose(asset)}
      asset=new T.Group();asset.add(file.scene);
      const box=new T.Box3().setFromObject(asset),size=box.getSize(new T.Vector3());
      const k=2.28/Math.max(size.x,size.y,size.z,.0001);
      asset.scale.setScalar(k);asset.position.copy(box.getCenter(new T.Vector3())).multiplyScalar(-k);
      asset.position.y=-box.min.y*k;
      controls.target.y=size.y*k/2;
      materials(asset,m=>m.wireframe=wire);world.add(asset);
      playing=false;mixer=null;
      if(file.animations.length){
        mixer=new T.AnimationMixer(file.scene);mixer.clipAction(file.animations[0]).play();
      }
      reset();return !!mixer;
    }
  };
}
