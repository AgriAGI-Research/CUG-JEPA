/* Scroll is never intercepted. Both tours require an explicit click. */
(() => {
  const $ = (s, el=document) => el.querySelector(s);
  const many = (s, el=document) => [...el.querySelectorAll(s)];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const gallery = $('.lead-fig');
  const select = many('.conditions button',gallery);
  const dots = $('.tour-dots',gallery);
  const tour = $('.tour-play',gallery);
  const player = $('.player',gallery);
  const grid = $('.pairs',gallery);
  const start = $('.start',gallery);
  const slides = select.map((example,i) => {
    const dot = document.createElement('button');
    dot.type='button';
    dot.setAttribute('aria-label', 'Example ' + (i+1) + ', ' + example.getAttribute('aria-label'));
    dot.addEventListener('click',()=>choose(i));
    dots.append(dot);
    return dot;
  });
  let index=0, timer=0, dispatch=false, swipeStart, previous;
  const advance = dir => (index+dir+select.length)%select.length;
  const button = (el,msg,symbol) => {
    $('span',el).textContent=msg;
    $('use',el).setAttribute('href','#ico-'+symbol);
  };
  function halt(){
    clearInterval(timer);
    timer=0;
    button(tour,'Play all','play');
    tour.setAttribute('aria-pressed','false');
    if(start.getAttribute('aria-label')==='Pause selected frames')start.click();
  }
  function show(i){
    const sign= i===advance(1) ? 1 : i===advance(-1) ? -1 : Math.sign(i-index);
    if(index!==i && !reduced.matches && grid.animate) {
      previous?.cancel();
      previous=grid.animate([{transform:'translateX('+(sign*17)+'%)',opacity:.12},{transform:'translateX(0)',opacity:1}],{duration:330,easing:'cubic-bezier(.2,.62,.35,1)'});
    }
    index=i;
    slides.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
  }
  function choose(i,auto=false){
    if(!auto)halt();
    dispatch=true;
    select[i].click();
    if(auto)start.click();
    dispatch=false;
  }
  select.forEach((el,i)=>el.addEventListener('click',()=>{
    if(!dispatch)halt();
    show(i);
  }));
  $('.back-case',gallery).onclick=()=>choose(advance(-1));
  $('.forward-case',gallery).onclick=()=>choose(advance(1));
  tour.onclick=()=>{
    if(timer){ halt();return; }
    choose(index,true);
    tour.setAttribute('aria-pressed','true');
    button(tour,'Pause','pause');
    timer=setInterval(()=>choose(advance(1),true),5000);
  };
  // The native single-case controls continue to work independently of the carousel.
  player.addEventListener('click',e=>{
    if(!timer || dispatch)return;
    if(e.target.closest('.start')) {
      clearInterval(timer);timer=0;
      button(tour,'Play all','play');
      tour.setAttribute('aria-pressed','false');
    }else halt();
  },true);
  player.addEventListener('input',()=>{if(timer)halt()});
  player.addEventListener('keydown',e=>{if(timer && ['ArrowLeft','ArrowRight'].includes(e.key))halt()});
  grid.addEventListener('touchstart',e=>{swipeStart=e.touches[0]},{passive:true});
  grid.addEventListener('touchend',e=>{
    if(!swipeStart)return;
    const dx=e.changedTouches[0].clientX-swipeStart.clientX;
    const dy=e.changedTouches[0].clientY-swipeStart.clientY;
    if(Math.abs(dx)>45 && Math.abs(dx)>Math.abs(dy)*1.4)choose(advance(dx>0 ? -1:1));
    swipeStart=null;
  },{passive:true});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)halt()});
  document.addEventListener('click',e=>{if(e.target.closest('#watch,.stage,.open-case,.sample'))halt()},true);
  window.addEventListener('pagehide',halt);
  show(0);
  const run=$('#cycle'), steps=many('.loop li,.loop .return'), display=$('#cycle-text');
  const labels=[
    'Encode the current observation and the goal.',
    'Search candidate action sequences in latent space.',
    'Execute the first five actions and observe the next state.',
    'Take one protected Adam step using recent feedback.',
    'Replan with the updated model. The next observation starts a new cycle.'
  ];
  let at=-1,clock;
  function step(i) {
    at=i;
    steps.forEach((item,n)=>item.classList.toggle('tracing',n===i));
    display.textContent=labels[i];
    if(i===4){clearInterval(clock);clock=null;button(run,'Trace again','reset');at=-1}
  }
  run.onclick=()=>{
    if(reduced.matches){button(run,'Next step','next');step(at+1);return}
    if(clock){clearInterval(clock);clock=null;button(run,'Resume','play');return}
    button(run,'Pause','pause');
    if(at<0)step(0);
    clock=setInterval(()=>step(at+1),2300);
  };
})();
