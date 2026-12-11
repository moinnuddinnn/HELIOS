import React from 'react';
import {createRoot} from 'react-dom/client';
import {animate, createScope, stagger} from 'animejs';
import './style.css';

const Arrow = ({down=false}) => <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{down ? <path d="M12 4v15m-6-6 6 6 6-6"/> : <path d="M5 12h14m-6-6 6 6-6 6"/>}</svg>;
const Sun = () => <svg aria-hidden="true" viewBox="0 0 48 48" fill="none"><circle cx="24" cy="24" r="10" stroke="currentColor" strokeWidth="1.5"/><circle cx="24" cy="24" r="17" stroke="currentColor" strokeWidth=".8" strokeDasharray="1 3"/><path d="M24 1v8m0 30v8M1 24h8m30 0h8M8 8l6 6m20 20 6 6M8 40l6-6m20-20 6-6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round"/></svg>;
const External = () => <svg aria-hidden="true" width="14" height="14" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.4"><path d="M5 15 15 5M5 5h10v10"/></svg>;
function safeUrl(value) {try {const url=new URL(value); return url.protocol==='https:'?url.href:null;} catch {return null;}}
function Atmosphere({variant=''}) {return <div className={'atmosphere '+variant} aria-hidden="true"><div className="halo"/><div className="orb"/><div className="orbit orbit-a"/><div className="orbit orbit-b"/><div className="orbit orbit-c"/><div className="grain"/></div>;}
class Landing extends React.Component {
  constructor(props){super(props);this.state={token:'',pending:false,error:'',githubUrl:'https://github.com/moinnuddinnn',googleUrl:''};this.root=React.createRef();this.controller=new AbortController();}
  componentDidMount(){
    if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches){
      this.scope=createScope({root:this.root.current}).add(()=>{animate('.reveal',{opacity:[0,1],translateY:[22,0],duration:950,delay:stagger(105),ease:'outQuart'});});
    }
    fetch('/welcome/profile.json',{signal:this.controller.signal,cache:'no-store'}).then(r=>r.ok?r.json():null).then(p=>{if(p)this.setState({githubUrl:safeUrl(p.githubUrl)||this.state.githubUrl,googleUrl:safeUrl(p.googleUrl)||''});}).catch(()=>{});
  }
  componentWillUnmount(){this.controller.abort();this.scope?.revert();}
  async connect(event){
    event.preventDefault();if(this.state.pending)return;
    const token=this.state.token.trim();this.setState({pending:true,error:'',token:''});
    try {
      const response=await fetch('/welcome/auth',{method:'POST',credentials:'same-origin',cache:'no-store',headers:{'X-Helios-Token':token},signal:this.controller.signal});
      if(!response.ok)throw new Error(response.status===401?'Invalid operator token. Please try again.':response.status===429?'Too many pending access requests. Try again shortly.':'The access service is unavailable. Check the HELIOS launcher.');
      window.location.assign('/studio?entry=welcome');
    } catch(error){if(error.name!=='AbortError')this.setState({pending:false,error:error.message==='Failed to fetch'?'Cannot reach the HELIOS coordinator.':error.message});}
  }
  render(){const {token,pending,error,githubUrl,googleUrl}=this.state;return <div className="landing" ref={this.root}>
    <a className="skip" href="#access">Skip to access portal</a>
    <section className="hero" id="top" aria-labelledby="hero-title">
      <Atmosphere/>
      <header className="topbar"><a className="brand" href="#top"><Sun/><span>HELIOS<span className="brand-sub">COMPUTE SYSTEMS</span></span></a><nav aria-label="Main navigation"><a href="#about">Overview</a><a href={githubUrl} target="_blank" rel="noreferrer">Source <External/></a></nav><a className="nav-cta" href="#access">Enter Studio <Arrow/></a></header>
      <main className="hero-content" id="about"><div className="hero-panel glass reveal"><div className="hero-top"><span className="eyebrow"><i/> ENERGY-AWARE INFRASTRUCTURE</span><span className="edition">RESEARCH EDITION / 02</span></div><div className="hero-copy"><p className="pretitle reveal">A more intelligent way to compute.</p><h1 id="hero-title" className="reveal">HELIOS<span>.</span></h1><p className="tagline reveal">Intelligence, <em>in balance.</em></p><p className="description reveal">A research platform for energy-aware AI computing.<br className="desktop-break"/> Intelligent scheduling, distributed execution and verifiable results.</p><a className="primary reveal" href="#access">Explore the platform <Arrow/></a></div><div className="hero-bottom"><span>01 / COMPUTE</span><span>02 / OPTIMIZE</span><span>03 / VERIFY</span></div></div></main>
      <div className="hero-footer"><span>DESIGNED FOR A MORE EFFICIENT COMPUTING FUTURE</span><a className="scroll-cue" href="#access">Scroll to enter <Arrow down/></a><span>HELIOS / 2026</span></div>
    </section>
    <section id="access" className="access" aria-labelledby="access-title"><Atmosphere variant="access-atmosphere"/><div className="access-inner"><div className="access-intro"><p className="eyebrow"><i/> 01 — OPERATOR ACCESS</p><h2 id="access-title">Enter the<br/> <em>control centre.</em></h2><p>Access the computational network, intelligent scheduling experiments and cryptographically verified execution records.</p><div className="local-note"><span className="status-dot"/> Local research environment</div></div><div className="access-card glass"><div className="access-card-top"><div className="mark"><Sun/></div><span className="edition">PRIVATE WORKSPACE</span></div><h3>Welcome to HELIOS.</h3><p>Enter your operator token to continue to Studio.</p><form onSubmit={e=>this.connect(e)}><label htmlFor="operator-token">Operator token</label><input id="operator-token" type="password" autoComplete="off" spellCheck="false" required value={token} onChange={e=>this.setState({token:e.target.value,error:''})} placeholder="Enter your access token" disabled={pending}/><button className="primary login" disabled={pending}>{pending?'Authenticating…':'Enter control centre'} <Arrow/></button><p className="form-error" role="alert">{error}</p></form><div className="security-note">Access is authenticated by the local HELIOS coordinator. Your token is not saved in browser storage.</div></div></div></section>
    <footer className="footer"><div className="footer-brand"><Sun/><div><strong>HELIOS</strong><p>Intelligence, in balance.</p></div></div><div className="footer-links"><a href={githubUrl} target="_blank" rel="noreferrer">GitHub <External/></a>{googleUrl?<a href={googleUrl} target="_blank" rel="noreferrer">Google <External/></a>:<span className="unconfigured" title="Configure your public Google profile link in profile.json">Google · not linked</span>}</div><small>© 2026 HELIOS · Research prototype</small></footer>
  </div>;}
}
createRoot(document.getElementById('root')).render(<Landing/>);
