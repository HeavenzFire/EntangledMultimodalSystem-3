'use strict';
const {createHandshake,establishSecureChannel}=require('./crypto');
const {PresenceRegistry}=require('./presence');

class PeerLinkTransport {
  constructor({identity,signal,iceServers=[],RTCPeerConnectionImpl=globalThis.RTCPeerConnection,cryptoApi=globalThis.crypto,onMessage=()=>{},onState=()=>{}}) {
    if(!identity?.fingerprint||!identity?.privateKey) throw new Error('A local signing identity is required');
    if(!signal||typeof signal.send!=='function') throw new Error('An authenticated signaling adapter is required');
    if(typeof RTCPeerConnectionImpl!=='function') throw new Error('WebRTC is unavailable in this runtime');
    Object.assign(this,{identity,signal,iceServers,RTCPeerConnectionImpl,crypto:cryptoApi,onMessage,onState});
    this.presence=new PresenceRegistry();
    this.connections=new Map();
    this.closed=false;
  }
  assertPeer(id,pin) {
    if(this.closed) throw new Error('PeerLink is closed');
    if(!id||typeof id!=='string'||id.length>128) throw new TypeError('Invalid peer id');
    if(!/^[a-f0-9]{64}$/.test(pin||'')) throw new Error('A 64-character pinned peer fingerprint is required');
    if(pin===this.identity.fingerprint) throw new Error('Peer identity must be distinct from local identity');
  }
  async createConnection(id,pin) {
    this.assertPeer(id,pin);
    if(this.connections.has(id)) throw new Error('Peer connection already exists');
    const pc=new this.RTCPeerConnectionImpl({iceServers:this.iceServers});
    const entry={pc,expectedFingerprint:pin,secure:null,handshake:null,channel:null,ready:false,remoteDescriptionSet:false,pendingCandidates:[],receiveQueue:Promise.resolve(),sendQueue:Promise.resolve()};
    this.connections.set(id,entry);
    pc.onicecandidate=e=>{
      if(e.candidate) Promise.resolve(this.signal.send(id,{type:'ice-candidate',candidate:e.candidate})).catch(err=>this.fail(id,err));
    };
    pc.onconnectionstatechange=()=>this.onState({peerId:id,state:pc.connectionState});
    pc.ondatachannel=e=>this.attachChannel(id,entry,e.channel);
    return entry;
  }
  async connect(id,pin) {
    const e=await this.createConnection(id,pin);
    const channel=e.pc.createDataChannel('peerlink.v1',{ordered:true});
    this.attachChannel(id,e,channel);
    await e.pc.setLocalDescription(await e.pc.createOffer());
    await this.signal.send(id,{type:'offer',description:e.pc.localDescription});
    return {peerId:id,state:'signaling',fingerprint:pin};
  }
  async acceptOffer(id,pin,description) {
    const e=await this.createConnection(id,pin);
    await e.pc.setRemoteDescription(description);
    e.remoteDescriptionSet=true;
    await this.flushCandidates(e);
    await e.pc.setLocalDescription(await e.pc.createAnswer());
    await this.signal.send(id,{type:'answer',description:e.pc.localDescription});
    return {peerId:id,state:'answer-sent',fingerprint:pin};
  }
  async acceptSignal(id,message) {
    const e=this.connections.get(id);
    if(!e) throw new Error('Unknown peer connection');
    if(message.type==='answer') {
      await e.pc.setRemoteDescription(message.description);
      e.remoteDescriptionSet=true;
      await this.flushCandidates(e);
    } else if(message.type==='ice-candidate') {
      if(e.remoteDescriptionSet) await e.pc.addIceCandidate(message.candidate);
      else e.pendingCandidates.push(message.candidate);
    } else throw new Error('Unsupported signaling message');
  }
  async flushCandidates(e) {
    const queued=e.pendingCandidates.splice(0);
    for(const candidate of queued) await e.pc.addIceCandidate(candidate);
  }
  attachChannel(id,e,ch) {
    e.channel=ch;
    ch.onopen=async()=>{
      try {
        e.handshake=await createHandshake(this.identity,this.crypto);
        ch.send(JSON.stringify({type:'peerlink-hello',hello:e.handshake.hello}));
        this.onState({peerId:id,state:'handshaking'});
      } catch(err) { this.fail(id,err); }
    };
    ch.onmessage=ev=>{e.receiveQueue=e.receiveQueue.then(()=>this.receive(id,e,ev.data)).catch(err=>this.fail(id,err));};
    ch.onclose=()=>this.onState({peerId:id,state:'closed'});
    ch.onerror=err=>this.fail(id,err);
  }
  async receive(id,e,raw) {
    if(typeof raw!=='string'||raw.length>2000000) throw new Error('Invalid or oversized PeerLink frame');
    const packet=JSON.parse(raw);
    if(packet.type==='peerlink-hello') {
      if(!e.handshake) throw new Error('Received handshake before local handshake');
      if(e.secure) throw new Error('Duplicate handshake rejected');
      e.secure=await establishSecureChannel(e.handshake,packet.hello,e.expectedFingerprint,this.crypto);
      e.ready=true;
      this.onState({peerId:id,state:'secure',fingerprint:e.expectedFingerprint});
      return;
    }
    if(!e.secure||!e.ready) throw new Error('Application data received before authenticated encryption');
    this.onMessage({peerId:id,value:await e.secure.decrypt(packet)});
  }
  send(id,value) {
    const e=this.connections.get(id);
    if(!e?.ready||e.channel?.readyState!=='open') return Promise.reject(new Error('Peer is not securely connected'));
    const task=e.sendQueue.then(async()=>{
      const frame=await e.secure.encrypt(value);
      if(e.channel?.readyState!=='open') throw new Error('Peer data channel closed during send');
      e.channel.send(JSON.stringify(frame));
    });
    e.sendQueue=task.catch(error=>{this.fail(id,error); throw error;});
    return task;
  }
  fail(id,error) {
    this.onState({peerId:id,state:'error',error:String(error?.message||error)});
    this.closePeer(id);
  }
  closePeer(id) {
    const e=this.connections.get(id);
    if(!e) return false;
    e.secure?.close();
    e.channel?.close();
    e.pc.close();
    this.connections.delete(id);
    this.presence.removePeer(id);
    return true;
  }
  close() {
    if(this.closed) return;
    this.closed=true;
    for(const id of this.connections.keys()) this.closePeer(id);
    this.presence.close();
  }
}
module.exports={PeerLinkTransport};
