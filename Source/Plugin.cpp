#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "Profiles.h"

namespace {
enum Param { simulator, quality, drive, bass, distance, noise, mix, output, bypass, autogain,
             resonance, reflections, rattle, generations, instability, width, highpass, lowpass,
             limiter, ceiling, studio, gate, fxOff, fxReverb, fxChorus, fxFlanger, fxDelay, count };
struct Control { const char* id; const char* name; float min, max, initial, step; };
constexpr Control controls[] = {
    {"sim","Simulator",0,profileCount-1,0,1},{"quality","Quality",0,100,85,.1f},
    {"drive","Drive",0,100,25,.1f},{"bass","Bass",-100,100,0,.1f},
    {"distance","Distance",0,100,0,.1f},{"noise","Noise",0,100,0,.1f},
    {"mix","Mix",0,100,100,.1f},{"output","Out",-24,12,0,.1f},
    {"bypass","Bypass",0,1,0,1},{"auto","Auto Gain",0,1,0,1},
    {"resonance","Resonance",0,200,100,.1f},{"reflections","Reflections",0,200,100,.1f},
    {"rattle","Mechanical Rattle",0,200,100,.1f},{"generations","Generations",1,10,1,1},
    {"instability","Instability",0,100,0,.1f},{"width","Stereo Width",0,200,100,.1f},
    {"hp","Output High-pass",0,3000,0,1},{"lp","Output Low-pass",1000,22000,22000,1},
    {"limiter","Safety Limiter",0,1,1,1},{"ceiling","Limiter Ceiling",-12,0,-.2f,.1f},
    {"studio","Studio Quality",0,1,0,1},{"gate","Noise Gate",0,1,1,1},
    {"fxOff","Turn Off FX",0,1,0,1},{"fxReverb","Reverb",-1,100,-1,1},
    {"fxChorus","Chorus",-1,100,-1,1},{"fxFlanger","Flanger",-1,100,-1,1},
    {"fxDelay","Delay",-1,100,-1,1}
};
using Values = std::array<float,count>;
using Biquad = juce::dsp::IIR::ArrayCoefficients<float>;
using Coeff = std::array<float,6>;

juce::AudioProcessorValueTreeState::ParameterLayout layout() {
    juce::AudioProcessorValueTreeState::ParameterLayout result;
    for (const auto& c : controls) {
        auto id = juce::ParameterID(c.id, 1);
        if (&c == controls) {
            juce::StringArray names;
            for (const auto& p : profiles) names.add(p.name);
            result.add(std::make_unique<juce::AudioParameterChoice>(id,c.name,names,0));
        } else if (c.max == 1.0f) {
            result.add(std::make_unique<juce::AudioParameterBool>(id,c.name,c.initial > 0));
        } else {
            result.add(std::make_unique<juce::AudioParameterFloat>(id,c.name,
                juce::NormalisableRange<float>(c.min,c.max,c.step),c.initial));
        }
    }
    return result;
}

std::array<float,4> presetFx(const Profile& p) {
    return {p.reverb,p.chorus,p.flanger,p.delay};
}

constexpr Coeff identity {1,0,0,1,0,0};
struct Filter {
    float z1 = 0, z2 = 0;
    float run(float x, const Coeff& c) {
        const float y = c[0]/c[3]*x + z1;
        z1 = (c[1]*x - c[4]*y)/c[3] + z2;
        z2 = (c[2]*x - c[5]*y)/c[3];
        return y;
    }
};

struct Response {
    Coeff hp, lp, bell, bassEq, outHp, outLp;
    float distanceGain, fidelity;
};
Response response(const Profile& p, const Values& v, double rate) {
    const float d = v[distance]*.01f;
    const float q = v[quality]*.01f;
    const float copy = v[generations]-1;
    const float hi = juce::jlimit(35.f,float(rate*.45),
        p.lowPass * (.23f+.77f*( &p==profiles ? juce::jmin(1.f,v[quality]/85.f) : q)) / (1.f + 3.4f*d + .12f*copy));
    const float lo = juce::jmin(hi*.93f,p.highPass*(1.f+.48f*(1-q)));
    const float boost = p.highPass < 100 ? 10.f : 4.f;
    const float band = juce::jmax(90.f, p.highPass*1.4f);
    const bool clean = &p == profiles;
    const bool neutralBandwidth=clean && v[quality]>=84.999f && d==0 && copy==0;
    const float resonanceGain=p.gainDb>0 ? p.gainDb*v[resonance]*.01f
                                         : juce::jmax(0.f,v[resonance]-100.f)*.08f;
    return {
        clean ? identity : Biquad::makeHighPass(rate,lo,.707f),
        neutralBandwidth ? identity : Biquad::makeLowPass(rate,hi,.707f),
        resonanceGain==0 ? identity : Biquad::makePeakFilter(rate,clean?180.f:p.resonance,1.25f,
            juce::Decibels::decibelsToGain(resonanceGain)),
        v[bass]==0 ? identity : Biquad::makeLowShelf(rate,band,.707f,
            juce::Decibels::decibelsToGain(boost*v[bass]*.01f)),
        v[highpass] < 1 ? identity : Biquad::makeHighPass(rate,v[highpass],.707f),
        v[lowpass] >= 22000 ? identity : Biquad::makeLowPass(rate,juce::jmin(v[lowpass],float(rate*.45)),.707f),
        1.f/(1.f+2.8f*d),q
    };
}

struct DelayLine {
    std::vector<float> data;
    size_t write=0;
    float read(float samples) const {
        const auto offset=size_t(samples), size=data.size();
        const auto a=(write+size-offset)%size, b=(a+size-1)%size;
        return data[a]+(samples-float(offset))*(data[b]-data[a]);
    }
    void push(float x) {
        data[write]=x;
        if (++write==data.size()) write=0;
    }
};

struct Channel {
    std::vector<float> history;
    DelayLine modulation,echo;
    Filter hp, lp, bell, bassEq, outHp, outLp;
    float envelope=0, low=0, rattleEnv=0, previous=0, colour=0, smear=0, held=0, clock=0;
    float agc=1, inputEnv=0, outputEnv=0, phase=0, dropout=0;
    int write=0;
    uint32_t rng=10391;
    float random() {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return float(rng >> 8) * (2.f / 16777216.f) - 1.f;
    }
    float tap(float delay) const {
        const int n=int(history.size()), offset=int(delay);
        const int a=(write+n-offset)%n, b=(a+n-1)%n;
        return history[size_t(a)] + (delay-offset)*(history[size_t(b)]-history[size_t(a)]);
    }
    void push(float x) {
        history[size_t(write)] = x;
        if (++write == int(history.size())) write=0;
    }
};

class Processor final : public juce::AudioProcessor {
public:
    Processor() : AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true)
                                                  .withOutput("Output",juce::AudioChannelSet::stereo(),true)),
                  state(*this,nullptr,"LarpSound",layout()) {
        for (int i=0; i<count; ++i) raw[size_t(i)]=state.getRawParameterValue(controls[i].id);
        for (int i=0; i<profileCount; ++i) for (int j=quality; j<count; ++j)
            custom[size_t(i)][size_t(j)]=controls[j].initial;
    }
    juce::AudioProcessorValueTreeState state;
    Values values() const {
        Values v{};
        for (int i=0; i<count; ++i) v[size_t(i)]=raw[size_t(i)]->load();
        return v;
    }
    void set(int i, float x) {
        auto* p=state.getParameter(controls[i].id);
        p->beginChangeGesture();
        p->setValueNotifyingHost(p->convertTo0to1(x));
        p->endChangeGesture();
    }
    int selected() const { return int(raw[simulator]->load()); }
    void select(int next) {
        const int previous=selected();
        if (previous==next) return;
        Values nextValues;
        {
            const juce::ScopedLock lock(presetMutex);
            custom[size_t(previous)]=values();
            nextValues=custom[size_t(next)];
        }
        set(simulator,float(next));
        restoreLocal(nextValues);
    }
    const juce::String getName() const override { return "LarpSound"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 4.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int,const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    juce::AudioProcessorParameter* getBypassParameter() const override { return state.getParameter("bypass"); }
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        const auto out=b.getMainOutputChannelSet();
        return b.getMainInputChannelSet()==out &&
            (out==juce::AudioChannelSet::mono() || out==juce::AudioChannelSet::stereo());
    }
    void prepareToPlay(double sr,int) override {
        rate=sr;
        for (size_t c=0;c<channels.size();++c) {
            channels[c]=Channel{};
            channels[c].rng+=uint32_t(c)*81301u;
            channels[c].history.assign(size_t(rate*.32)+16,0);
            channels[c].modulation.data.assign(size_t(rate*.025)+16,0);
            channels[c].echo.data.assign(size_t(rate*.35)+16,0);
        }
        smooth=values();
        active=target=int(smooth[simulator]);
        reverbEngine.setSampleRate(rate);
        reverbEngine.reset();
        reverbEngine.setParameters({.68f,.55f,.32f,0.f,1.f,0.f});
        fxPhase=0;
        updateFxTargets(smooth);
        for (int i=fxReverb;i<=fxDelay;++i) smooth[size_t(i)]=fxTargets[size_t(i-fxReverb)];
        fade=1;
        tick=0;
    }
    void releaseResources() override {}
    void processBlock(juce::AudioBuffer<float>&,juce::MidiBuffer&) override;
    void getStateInformation(juce::MemoryBlock& dest) override {
        auto tree=state.copyState();
        tree.setProperty("advanced",advanced.load(),nullptr);
        tree.setProperty("editorWidth",editorWidth.load(),nullptr);
        juce::ValueTree presetStates("PresetStates");
        {
            const juce::ScopedLock lock(presetMutex);
            for (int index=0;index<profileCount;++index) {
                const auto& settings=custom[size_t(index)];
                juce::ValueTree entry("Preset");
                for (int i=quality;i<count;++i)
                    if (isPresetLocal(i) && settings[size_t(i)]!=controls[i].initial)
                        entry.setProperty(controls[i].id,settings[size_t(i)],nullptr);
                if (entry.getNumProperties()>0) {
                    entry.setProperty("index",index,nullptr);
                    presetStates.appendChild(entry,nullptr);
                }
            }
        }
        const auto previous=tree.getChildWithName("PresetStates");
        if (previous.isValid()) tree.removeChild(previous,nullptr);
        tree.appendChild(presetStates,nullptr);
        if (auto xml=tree.createXml()) copyXmlToBinary(*xml,dest);
    }
    void setStateInformation(const void* bytes,int size) override {
        auto xml=getXmlFromBinary(bytes,size);
        if (xml==nullptr || !xml->hasTagName(state.state.getType())) return;
        auto tree=juce::ValueTree::fromXml(*xml);
        advanced=bool(tree.getProperty("advanced",false));
        editorWidth=int(tree.getProperty("editorWidth",760));
        for (int i=fxOff;i<=fxDelay;++i) {
            const auto& control=controls[i];
            if (tree.getChildWithProperty("id",control.id).isValid()) continue;
            juce::ValueTree parameter("PARAM");
            parameter.setProperty("id",control.id,nullptr);
            parameter.setProperty("value",control.initial,nullptr);
            tree.appendChild(parameter,nullptr);
        }
        const auto presetStates=tree.getChildWithName("PresetStates");
        {
            const juce::ScopedLock lock(presetMutex);
            for (auto& settings:custom)
                for (int i=quality;i<count;++i) settings[size_t(i)]=controls[i].initial;
            for (const auto& entry:presetStates) {
                const int profile=int(entry.getProperty("index",-1));
                if (profile<0 || profile>=profileCount) continue;
                for (int i=quality;i<count;++i) {
                    if (!isPresetLocal(i)) continue;
                    const auto& c=controls[i];
                    const auto value=float(entry.getProperty(c.id,c.initial));
                    if (std::isfinite(value))
                        custom[size_t(profile)][size_t(i)]=juce::jlimit(c.min,c.max,value);
                }
            }
        }
        if (presetStates.isValid()) tree.removeChild(presetStates,nullptr);
        state.replaceState(tree);
    }
    std::atomic<float> inputPeak{0}, outputPeak{0};
    std::atomic<bool> advanced{false};
    std::atomic<int> editorWidth{760};
private:
    void updateFxTargets(const Values& v) {
        fxTargets=presetFx(profiles[active]);
        for (int i=fxReverb;i<=fxDelay;++i)
            if (v[size_t(i)]>=0) fxTargets[size_t(i-fxReverb)]=v[size_t(i)];
    }
    static bool isPresetLocal(int i) {
        return (i>=quality && i<=noise) || (i>=resonance && i<=gate) || i>=fxReverb;
    }
    void restoreLocal(const Values& v) {
        for (int i=quality;i<count;++i)
            if (isPresetLocal(i)) set(i,v[size_t(i)]);
    }
    std::array<std::atomic<float>*,count> raw{};
    juce::CriticalSection presetMutex;
    std::array<Values,profileCount> custom{};
    Values smooth{};
    std::array<Channel,2> channels{};
    Response filters{};
    juce::Reverb reverbEngine;
    std::array<float,4> fxTargets{};
    float fxPhase=0;
    double rate=48000;
    int active=0,target=0,tick=0;
    float fade=1, outputGain=1, limit=1, driveGain=1, holdRate=1, levels=32768;
};
void Processor::processBlock(juce::AudioBuffer<float>& buffer,juce::MidiBuffer&) {
    juce::ScopedNoDenormals noDenormals;
    const auto v=values();
    const int n=buffer.getNumChannels();
    const float sr=float(rate), smoothing=1.f-std::exp(-1.f/(.018f*sr));
    const float fadeStep=1.f/(.009f*sr);
    const float envAttack=1.f-std::exp(-1.f/(.004f*sr));
    const float envRelease=1.f-std::exp(-1.f/(.095f*sr));
    const float lowSpeed=1.f-std::exp(-750.f/sr);
    const float agcSpeed=1.f-std::exp(-1.f/(.28f*sr));
    float inPeak=0,outPeak=0;
    target=int(v[simulator]);
    updateFxTargets(v);
    auto* const* samples=buffer.getArrayOfWritePointers();
    for (int i=0;i<buffer.getNumSamples();++i) {
        if (active!=target) {
            fade=juce::jmax(0.f,fade-fadeStep);
            if (fade==0) {
                active=target;
                updateFxTargets(v);
                tick=0;
                for (auto& c : channels) {
                    c.hp={}; c.lp={}; c.bell={}; c.bassEq={};
                    c.envelope=0; c.agc=1; c.clock=1; c.dropout=0;
                }
            }
        } else fade=juce::jmin(1.f,fade+fadeStep);
        const auto& p=profiles[active];
        for (int j=quality;j<=fxOff;++j) smooth[size_t(j)]+=smoothing*(v[size_t(j)]-smooth[size_t(j)]);
        for (int j=fxReverb;j<=fxDelay;++j)
            smooth[size_t(j)]+=smoothing*(fxTargets[size_t(j-fxReverb)]-smooth[size_t(j)]);
        if (tick--<=0) {
            tick=31;
            filters=response(p,smooth,rate);
            outputGain=juce::Decibels::decibelsToGain(smooth[output]);
            limit=juce::Decibels::decibelsToGain(smooth[ceiling]);
            driveGain=active==0 ? 1.f+juce::jmax(0.f,smooth[drive]-25.f)*.035f
                                  : 1.f+p.drive*.034f*(.2f+.018f*smooth[drive]);
            const float wear=(1.f-filters.fidelity)*.42f + .028f*(smooth[generations]-1.f)
                + p.digital*.0065f;
            holdRate=juce::jlimit(.035f,1.f,(52000.f*std::pow(.14f,wear*1.8f))/sr);
            levels=std::exp2(juce::jlimit(3.f,16.f,16.f-wear*12.f));
        }

        const bool clean=active==0;
        const float wetMix=fade*smooth[mix]*.01f;
        const float bypassMix=1.f-smooth[bypass];
        const float depth=smooth[distance]*.01f;
        const bool useStudio=v[studio]>.5f;
        const float roomDelay=juce::jmax(3.f,(p.roomMs>0 ? p.roomMs : 22.f)*sr*.001f);
        float dry[2]{}, wet[2]{};
        for (int ch=0;ch<n;++ch) {
            auto& c=channels[size_t(ch)];
            float x=samples[ch][i];
            if (!std::isfinite(x)) x=0;
            dry[ch]=x;
            inPeak=juce::jmax(inPeak,std::abs(x));
            if (wetMix*bypassMix<.00001f) {
                c.push(0);
                wet[ch]=x;
                continue;
            }
            x=c.bassEq.run(c.bell.run(c.lp.run(c.hp.run(x,filters.hp),filters.lp),filters.bell),filters.bassEq);
            const float rect=std::abs(x);
            c.envelope+=(rect>c.envelope?envAttack:envRelease)*(rect-c.envelope);
            c.low+=lowSpeed*(x-c.low);
            c.rattleEnv+=envRelease*(std::abs(c.low)-c.rattleEnv);
            const float comp=1.f/(1.f+(clean?0.f:p.compression)*.021f*juce::jmax(0.f,c.envelope-.12f));
            const float random=c.random();
            c.colour+=lowSpeed*(random-c.colour);
            float clipped=x*comp;
            const auto saturate=[gain=driveGain](float s) {
                const float t=s*gain;
                return t/(1.f+std::abs(t)*.36f);
            };
            if (clean ? driveGain>1.f : p.drive>0) {
                if (useStudio)
                    clipped=.25f*saturate(c.previous)+.5f*saturate((c.previous+clipped)*.5f)+.25f*saturate(clipped);
                else
                    clipped=saturate(clipped);
            }
            c.previous=x*comp;
            x=clipped;
            const float rattleAmount=p.rattle>0 ? p.rattle*smooth[rattle]*.01f
                : juce::jmax(0.f,smooth[rattle]-100.f)*.004f;
            if (rattleAmount>0) {
                const float trigger=juce::jlimit(0.f,1.f,(c.rattleEnv-.031f)*12.f);
                x+=rattleAmount*trigger*(.15f*(random-c.colour)+.31f*std::tanh(24.f*c.low));
            }
            const float roomAmount=p.roomMix>0 ? p.roomMix*smooth[reflections]*.01f
                : juce::jmax(0.f,smooth[reflections]-100.f)*.004f;
            if (roomAmount>0 || depth>0) {
                const float spread=ch==0?1.f:1.13f;
                const float taps=.57f*c.tap(roomDelay*spread)-.23f*c.tap(roomDelay*.61f*spread)
                    +.22f*c.tap(roomDelay*1.77f/spread);
                if (!p.tape) c.push(x);
                x=filters.distanceGain*x + taps*juce::jmin(.94f,roomAmount+.25f*depth);
            } else x*=filters.distanceGain;
            c.phase+=1.f/sr;
            if (c.phase>=1.f) c.phase-=1.f;
            if (p.tape) {
                const float modulation=.0024f+.0013f*std::sin(juce::MathConstants<float>::twoPi*c.phase)
                    +.00031f*std::sin(juce::MathConstants<float>::twoPi*7.f*c.phase);
                const float tap=c.tap(juce::jmax(2.f,modulation*sr));
                c.push(x);
                x=.42f*x+.58f*tap;
            } else if (roomAmount==0 && depth==0) c.push(x);
            if (p.microphone) {
                const float targetAgc=juce::jlimit(.55f,2.f,.19f/(.095f+c.envelope));
                c.agc+=agcSpeed*(targetAgc-c.agc);
                x*=c.agc;
            }
            const float unstable=smooth[instability]*.01f;
            if (p.digital>0) {
                const float smearSpeed=juce::jlimit(.02f,.85f,(14000.f-p.digital*120.f)/sr);
                c.smear+=smearSpeed*(x-c.smear);
                x+=juce::jmin(.75f,p.digital*.006f+.025f*(smooth[generations]-1.f))*(c.smear-x);
                c.clock+=holdRate*(1.f+unstable*.18f*random);
                if (c.clock>=1.f) {
                    c.clock-=1.f;
                    if (c.dropout<=0) c.held=std::round(x*levels)/levels;
                }
                x=c.held;
                const bool skips=p.digital>=85 || std::strstr(p.name,"Scratched")!=nullptr;
                if (random>.9997f-unstable*.001f && c.dropout<=0 && (skips || unstable>.05f))
                    c.dropout=sr*(skips?.023f:.010f)*(1.f+unstable);
                if (c.dropout>0) {
                    c.dropout-=1.f;
                    x*=skips?.19f:.55f;
                }
            } else if (unstable>.001f) {
                x*=1.f+.42f*unstable*std::sin(juce::MathConstants<float>::twoPi*c.phase);
            }
            if (smooth[noise]>.0001f) {
                float texture=p.tape?(random-.6f*c.colour):.55f*random+.45f*c.colour;
                if (p.rattle>.19f) texture=3.1f*c.colour+.12f*random;
                else if (p.roomMs>=22.f) texture=4.9f*c.colour;
                else if (p.digital>35.f) texture=std::abs(random)>.97f?random:.09f*random;
                const float gateGain=v[gate]>.5f ? juce::jmin(1.f,c.envelope*260.f):1.f;
                x+=texture*gateGain*.00042f*smooth[noise];
            }
            c.inputEnv+=envRelease*(std::abs(dry[ch])-c.inputEnv);
            c.outputEnv+=envRelease*(std::abs(x)-c.outputEnv);
            const float correction=juce::jlimit(.65f,2.8f,(.018f+c.inputEnv)/(.018f+c.outputEnv));
            wet[ch]=x*(1.f+smooth[autogain]*(correction-1.f));
        }
        if (n==2 && !clean) {
            const float mid=.5f*(wet[0]+wet[1]);
            const float side=.5f*(wet[0]-wet[1])*p.width;
            wet[0]=mid+side; wet[1]=mid-side;
        }
        const float fxGain=.01f*(1.f-smooth[fxOff]);
        const float echoMix=smooth[fxDelay]*fxGain;
        const float chorusMix=smooth[fxChorus]*fxGain;
        const float flangeMix=smooth[fxFlanger]*fxGain;
        const float reverbMix=smooth[fxReverb]*fxGain;
        const float fxInput=(wetMix*bypassMix>1.e-5f) ? 1.f-smooth[fxOff] : 0.f;

        fxPhase+=.28f/sr;
        if (fxPhase>=1.f) fxPhase-=1.f;
        for (int ch=0;ch<n;++ch) {
            auto& c=channels[size_t(ch)];
            const float x=wet[ch];
            float y=x;
            if (chorusMix+flangeMix>1.e-5f) {
                const float wave=std::sin(juce::MathConstants<float>::twoPi*(fxPhase+(ch==0?0.f:.33f)));
                const float chorusTap=c.modulation.read((.014f+.004f*wave)*sr);
                const float flangeTap=c.modulation.read((.0024f-.0018f*wave)*sr);
                y+=.64f*chorusMix*(chorusTap-.55f*x)+.74f*flangeMix*flangeTap;
            }
            c.modulation.push(x*fxInput);
            const float echo=c.echo.read((ch==0?.218f:.267f)*sr);
            c.echo.push(y*fxInput+.30f*echo*(echoMix>1.e-5f ? 1.f : 0.f));
            wet[ch]=y+echoMix*echo;
        }
        float tail[2]{wet[0]*fxInput,wet[1]*fxInput};
        if (reverbMix<1.e-5f) tail[0]=tail[1]=0;
        if (n==2) reverbEngine.processStereo(tail,tail+1,1);
        else reverbEngine.processMono(tail,1);
        for (int ch=0;ch<n;++ch) wet[ch]+=reverbMix*tail[ch];

        float effected[2]{};
        for (int ch=0;ch<n;++ch) {
            auto& c=channels[size_t(ch)];
            float x=dry[ch]+wetMix*(wet[ch]-dry[ch]);
            x=c.outLp.run(c.outHp.run(x,filters.outHp),filters.outLp);
            effected[ch]=x*outputGain;
        }
        if (n==2) {
            const float mid=.5f*(effected[0]+effected[1]);
            const float side=.005f*(effected[0]-effected[1])*smooth[width];
            effected[0]=mid+side; effected[1]=mid-side;
        }
        for (int ch=0;ch<n;++ch) {
            const float x=effected[ch]+smooth[limiter]*(juce::jlimit(-limit,limit,effected[ch])-effected[ch]);
            const float y=dry[ch]+bypassMix*(x-dry[ch]);
            samples[ch][i]=std::isfinite(y)?y:0.f;
            outPeak=juce::jmax(outPeak,std::abs(samples[ch][i]));
        }
    }
    inputPeak.store(juce::jmax(inPeak,inputPeak.load()*.85f));
    outputPeak.store(juce::jmax(outPeak,outputPeak.load()*.85f));
}


class IconButton final : public juce::TextButton {
public:
    enum class Icon { power, theme, dice };
    explicit IconButton(Icon shape) : icon(shape) {}

    void showLightTheme(bool light) {
        lightTheme=light;
        setTitle(light ? "Switch to dark mode" : "Switch to light mode");
        setTooltip(getTitle());
        repaint();
    }
private:
    void paintButton(juce::Graphics& g,bool highlighted,bool down) override {
        juce::TextButton::paintButton(g,highlighted,down);
        g.setColour(findColour(getToggleState()?textColourOnId:textColourOffId));
        const auto centre=getLocalBounds().toFloat().getCentre();
        const float x=centre.x, y=centre.y;
        if (icon==Icon::dice) {
            g.drawRoundedRectangle(x-7.f,y-7.f,14.f,14.f,2.8f,1.5f);
            for (const auto& pip : {juce::Point<float>{-3.f,-3.f},{0.f,0.f},{3.f,3.f}})
                g.fillEllipse(x+pip.x-1.f,y+pip.y-1.f,2.f,2.f);
        } else if (icon==Icon::power) {
            juce::Path ring;
            ring.addCentredArc(x,y,6.f,6.f,0.f,.64f,juce::MathConstants<float>::twoPi-.64f,true);
            g.strokePath(ring,juce::PathStrokeType(1.7f,juce::PathStrokeType::curved,juce::PathStrokeType::rounded));
            g.drawLine(x,y-8.f,x,y-.7f,1.7f);
        } else if (lightTheme) {
            juce::Path moon;
            moon.startNewSubPath(x+1.8f,y-7.4f);
            moon.cubicTo(x-10.f,y-8.f,x-10.f,y+8.f,x,y+7.5f);
            moon.cubicTo(x+3.7f,y+7.5f,x+6.4f,y+5.4f,x+7.4f,y+2.5f);
            moon.cubicTo(x+.4f,y+5.f,x-3.4f,y-2.f,x+1.8f,y-7.4f);
            moon.closeSubPath();
            g.fillPath(moon);
        } else {
            g.drawEllipse(x-3.4f,y-3.4f,6.8f,6.8f,1.5f);
            for (int i=0;i<8;++i) {
                const float angle=float(i)*juce::MathConstants<float>::pi*.25f;
                const float dx=std::cos(angle), dy=std::sin(angle);
                g.drawLine(x+5.4f*dx,y+5.4f*dy,x+7.8f*dx,y+7.8f*dy,1.4f);
            }
        }
    }
    Icon icon;
    bool lightTheme=false;
};

class EditorTheme final : public juce::LookAndFeel_V4 {
    void drawRotarySlider(juce::Graphics& g,int x,int y,int w,int h,float position,
                          float start,float end,juce::Slider& slider) override {
        const float radius=.5f*float(juce::jmin(juce::jmin(w,h),h>=50?54:36))-3.f;
        if (radius<=0) return;
        const juce::Point<float> centre{float(x)+.5f*float(w),float(y)+.5f*float(h)};
        const juce::PathStrokeType stroke(2.f,juce::PathStrokeType::curved,juce::PathStrokeType::rounded);
        juce::Path track;
        track.addCentredArc(centre.x,centre.y,radius,radius,0.f,start,end,true);
        g.setColour(slider.findColour(juce::Slider::rotarySliderOutlineColourId));
        g.strokePath(track,stroke);

        const float angle=start+position*(end-start);
        auto accent=slider.findColour(juce::Slider::rotarySliderFillColourId);
        if (slider.isEnabled() && position>0.f) {
            juce::Path value;
            value.addCentredArc(centre.x,centre.y,radius,radius,0.f,start,angle,true);
            g.setColour(accent);
            g.strokePath(value,stroke);
        }
        const auto marker=centre+juce::Point<float>{radius*std::sin(angle),-radius*std::cos(angle)};
        g.setColour(accent.withMultipliedAlpha(slider.isEnabled()?1.f:.35f));
        g.fillEllipse(juce::Rectangle<float>(5.f,5.f).withCentre(marker));
    }
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit Editor(Processor& owner) : AudioProcessorEditor(owner), processor(owner), prefs(options()) {
        setLookAndFeel(&theme);
        light=bool(prefs.getBoolValue("light"));
        recent=decode(prefs.getValue("recent"));
        for (int i=quality;i<count;++i) {
            if (i==bypass || i==autogain || i==fxOff) continue;
            auto& knob=knobs[size_t(i)];
            const auto& c=controls[i];
            knob.setSliderStyle(i<=output?juce::Slider::RotaryHorizontalVerticalDrag:juce::Slider::LinearHorizontal);
            knob.setTextBoxStyle(i<=output?juce::Slider::TextBoxBelow:juce::Slider::TextBoxRight,false,66,19);
            knob.setDoubleClickReturnValue(true,c.initial);
            knob.setTooltip(c.name);
            addAndMakeVisible(knob);
            attachments[size_t(i)]=std::make_unique<Attachment>(processor.state,c.id,knob);
            if (i==resonance || i==reflections || i==rattle) {
                const auto hasNativeAmount=[this,i] {
                    const auto& profile=profiles[processor.selected()];
                    if (i==resonance) return profile.gainDb>0;
                    if (i==reflections) return profile.roomMix>0;
                    return profile.rattle>0;
                };
                knob.textFromValueFunction=[hasNativeAmount](double value) {
                    const double amount=hasNativeAmount() ? value : juce::jmax(0.0,value-100.0);
                    return juce::String(juce::roundToInt(amount))+"%";
                };
                knob.valueFromTextFunction=[hasNativeAmount](const juce::String& input) {
                    return input.getDoubleValue()+(hasNativeAmount()?0.0:100.0);
                };
            }
            if (i>=fxReverb) {
                knob.textFromValueFunction=[this,i](double value) {
                    const auto amounts=presetFx(profiles[processor.selected()]);
                    const double amount=value<0 ? amounts[size_t(i-fxReverb)] : value;
                    return juce::String(juce::roundToInt(amount))+"%";
                };
                knob.valueFromTextFunction=[](const juce::String& input) {
                    return input.trim().equalsIgnoreCase("Preset") ? -1.0 : input.getDoubleValue();
                };
                knob.updateText();
            }
            auto& label=labels[size_t(i)];
            label.setText(c.name,juce::dontSendNotification);
            label.setJustificationType(i<=output?juce::Justification::centred:juce::Justification::centredLeft);
            addAndMakeVisible(label);
        }
        init(ag,"Auto Gain",[this]{ toggle(autogain); });
        init(advancedButton,"Advanced",[this]{
            processor.advanced=!processor.advanced.load();
            const int w=getWidth();
            setResizeLimits(640,minHeight(),1140,minHeight());
            setSize(w,minHeight());
            refresh();
        });
        init(mode,"",[this]{
            light=!light; prefs.setValue("light",light); prefs.saveIfNeeded(); updateTheme();
        });
        init(power,"",[this]{ toggle(bypass); });
        power.setTitle("Plugin power");
        init(previous,"<",[this]{ select((processor.selected()+profileCount-1)%profileCount); });
        init(next,">",[this]{ select((processor.selected()+1)%profileCount); });
        init(menu,"Simulator",[this]{ showMenu(); });
        init(dice,"",[this]{ randomize(); });
        dice.setTitle("Random preset");
        dice.setTooltip("Choose a different preset at random");
        init(fx,"FX On",[this]{ toggle(fxOff); });
        fxHeading.setText("Effects",juce::dontSendNotification);
        addChildComponent(fxHeading);
        description.setJustificationType(juce::Justification::centredLeft);
        description.setMinimumHorizontalScale(.75f);
        addAndMakeVisible(description);


        setResizable(true,true);
        setResizeLimits(640,minHeight(),1140,minHeight());
        setSize(juce::jlimit(640,1140,processor.editorWidth.load()),minHeight());
        updateTheme();
        refresh();
        startTimerHz(24);
    }
    ~Editor() override { setLookAndFeel(nullptr); }
    void resized() override {
        using R=juce::Rectangle<int>;
        const int w=getWidth();
        processor.editorWidth=w;
        previous.setBounds(148,13,24,28);
        menu.setBounds(176,13,w-422,28);
        next.setBounds(w-242,13,24,28);
        dice.setBounds(w-214,13,30,28);
        advancedButton.setBounds(w-178,13,89,28);
        ag.setBounds(103,433,85,28);
        mode.setBounds(w-83,13,30,28);
        power.setBounds(w-47,13,30,28);
        description.setBounds(18,48,w-36,25);
        graph=R(17,79,w-34,197);
        const int step=(w-34)/5;
        for (int i=quality;i<=noise;++i) {
            const int left=17+(i-quality)*step;
            labels[size_t(i)].setBounds(left,301,step,20);
            knobs[size_t(i)].setBounds(left,322,step,76);
        }
        labels[output].setBounds(w-197,405,87,17);
        knobs[output].setBounds(w-197,422,87,59);
        labels[mix].setBounds(w-104,405,87,17);
        knobs[mix].setBounds(w-104,422,87,59);
        fx.setBounds(17,433,78,28);
        layoutAdvanced();
    }
    void paint(juce::Graphics& g) override {
        g.fillAll(background);
        g.setColour(textColour);
        g.setFont(juce::FontOptions(25.f,juce::Font::bold));
        g.drawText("LarpSound",17,10,124,37,juce::Justification::centredLeft);
        paintGraph(g);
        if (processor.advanced) {
            g.setColour(textColour.withAlpha(.28f));
            g.drawHorizontalLine(487,17.f,float(getWidth()-17));
        }
    }
    void paintOverChildren(juce::Graphics& g) override {
        if (params[bypass]>.5f) {
            g.setColour(background.withAlpha(.43f));
            g.fillRect(0,47,getWidth(),getHeight()-47);
        }
    }
private:
    using Attachment=juce::AudioProcessorValueTreeState::SliderAttachment;
    static juce::PropertiesFile::Options options() {
        juce::PropertiesFile::Options o;
        o.applicationName="LarpSound"; o.filenameSuffix="settings";
        o.folderName="polS Software"; o.millisecondsBeforeSaving=-1;
        return o;
    }
    static juce::Array<int> decode(const juce::String& s) {
        juce::Array<int> result;
        for (const auto& word : juce::StringArray::fromTokens(s,",",""))
            if (word.isNotEmpty()) {
                int i=word.getIntValue();
                if (i>=0 && i<profileCount) result.addIfNotAlreadyThere(i);
            }
        return result;
    }
    void persist(const char* key,const juce::Array<int>& list) {
        juce::StringArray ids;
        for (int id:list) ids.add(juce::String(id));
        prefs.setValue(key,ids.joinIntoString(","));
        prefs.saveIfNeeded();
    }
    void init(juce::TextButton& b,const char* name,std::function<void()> action) {
        b.setButtonText(name); b.onClick=std::move(action); addAndMakeVisible(b);
    }
    int minHeight() const { return processor.advanced?729:489; }
    void toggle(int p) { processor.set(p,params[size_t(p)]>.5f?0:1); refresh(); }
    void select(int id) {
        processor.select(id);
        recent.removeAllInstancesOf(id);
        recent.insert(0,id);
        if (recent.size()>8) recent.removeLast();
        persist("recent",recent);
        refresh();
    }
    void showMenu() {
        juce::PopupMenu catalog;
        if (!recent.isEmpty()) {
            juce::PopupMenu submenu;
            for (int i:recent) submenu.addItem(i+1,profiles[i].name,true,i==processor.selected());
            catalog.addSubMenu("Recent",submenu);
        }
        for (int i=0;i<profileCount;) {
            const juce::String category=profiles[i].category;
            juce::PopupMenu submenu;
            do {
                submenu.addItem(i+1,profiles[i].name,true,i==processor.selected());
                ++i;
            } while (i<profileCount && category==profiles[i].category);
            catalog.addSubMenu(category,submenu);
        }
        catalog.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(menu).withMinimumWidth(245),
            [safe=juce::Component::SafePointer<Editor>(this)](int id) { if (safe && id>0) safe->select(id-1); });
    }
    void randomize() {
        const int current=processor.selected();
        const int choice=juce::Random::getSystemRandom().nextInt(profileCount-1);
        select(choice+(choice>=current ? 1 : 0));
    }
    void timerCallback() override { refresh(); }
    void refresh() {
        params=processor.values();
        const int current=processor.selected();
        const auto& p=profiles[current];
        if (current!=displayed) {
            for (int i=fxReverb;i<=fxDelay;++i) knobs[size_t(i)].updateText();
            menu.setButtonText(juce::String(p.name)+"  "+juce::String::charToString(0x25be));
            description.setText(p.description,juce::dontSendNotification);
            menu.setTooltip(p.description);

        }
        if (current!=displayed || displayedAdvanced!=processor.advanced) {
            displayed=current;
            displayedAdvanced=processor.advanced;
            if (getHeight()!=minHeight()) {
                setResizeLimits(640,minHeight(),1140,minHeight());
                setSize(getWidth(),minHeight());
            }
            layoutAdvanced();
        }
        const bool effectsOff=params[fxOff]>.5f;
        fx.setToggleState(effectsOff,juce::dontSendNotification);
        fx.setButtonText(effectsOff ? "FX Off" : "FX On");
        const auto defaults=presetFx(p);
        for (int i=fxReverb;i<=fxDelay;++i)
            knobs[size_t(i)].setTooltip(juce::String("Preset amount: ")+
                juce::String(int(defaults[size_t(i-fxReverb)]))+"%. Double-click to restore it.");
        ag.setToggleState(params[autogain]>.5f,juce::dontSendNotification);
        advancedButton.setToggleState(processor.advanced,juce::dontSendNotification);
        power.setToggleState(params[bypass]>.5f,juce::dontSendNotification);
        power.setTooltip(params[bypass]>.5f ? "Turn processing on" : "Turn processing off");
        repaint();
    }
    void updateTheme() {
        background=juce::Colour(light?0xffe9e8e5:0xff16181c);
        panel=juce::Colour(light?0xfff8f7f4:0xff202329);
        textColour=juce::Colour(light?0xff222329:0xffededef);
        accent=juce::Colour(light?0xffaf293a:0xfff0606e);
        theme.setColour(juce::TextButton::buttonColourId,panel.brighter(light?-.05f:.08f));
        theme.setColour(juce::TextButton::buttonOnColourId,accent);
        theme.setColour(juce::TextButton::textColourOffId,textColour);
        theme.setColour(juce::TextButton::textColourOnId,light?juce::Colours::white:background);
        theme.setColour(juce::Label::textColourId,textColour);
        theme.setColour(juce::Label::textWhenEditingColourId,textColour);
        theme.setColour(juce::TextEditor::textColourId,textColour);
        theme.setColour(juce::TextEditor::backgroundColourId,panel);
        theme.setColour(juce::TextEditor::highlightColourId,accent);
        theme.setColour(juce::TextEditor::highlightedTextColourId,light?juce::Colours::white:background);
        theme.setColour(juce::CaretComponent::caretColourId,textColour);
        theme.setColour(juce::Slider::rotarySliderFillColourId,accent);
        theme.setColour(juce::Slider::rotarySliderOutlineColourId,panel.contrasting(.18f));
        theme.setColour(juce::Slider::thumbColourId,accent);
        theme.setColour(juce::Slider::textBoxTextColourId,textColour);
        theme.setColour(juce::Slider::textBoxOutlineColourId,panel.contrasting(.12f));
        theme.setColour(juce::Slider::textBoxBackgroundColourId,panel);
        theme.setColour(juce::PopupMenu::backgroundColourId,panel);
        theme.setColour(juce::PopupMenu::textColourId,textColour);
        theme.setColour(juce::PopupMenu::highlightedBackgroundColourId,accent);
        theme.setColour(juce::PopupMenu::highlightedTextColourId,light?juce::Colours::white:background);
        mode.showLightTheme(light);
        sendLookAndFeelChange();
        repaint();
    }
    void layoutAdvanced() {
        int index=0;
        for (int i=resonance;i<=gate;++i) {
            auto& k=knobs[size_t(i)]; auto& label=labels[size_t(i)];
            k.setVisible(processor.advanced);
            k.updateText();
            label.setVisible(k.isVisible());
            if (!k.isVisible()) continue;
            const int columnWidth=(getWidth()-38)/2;
            const int x=19+(index%2)*columnWidth, y=497+(index/2)*25;
            label.setBounds(x,y,133,23); k.setBounds(x+133,y,columnWidth-141,23);
            ++index;
        }
        const int columnWidth=(getWidth()-38)/2;
        const int sectionY=502+((index+1)/2)*25;
        fxHeading.setVisible(processor.advanced);
        fxHeading.setBounds(19,sectionY,getWidth()-38,22);
        for (int i=fxReverb;i<=fxDelay;++i) {
            const int slot=i-fxReverb;
            const int x=19+(slot%2)*columnWidth, y=sectionY+23+(slot/2)*25;
            auto& knob=knobs[size_t(i)];
            auto& label=labels[size_t(i)];
            knob.setVisible(processor.advanced);
            label.setVisible(processor.advanced);
            label.setBounds(x,y,133,23);
            knob.setBounds(x+133,y,columnWidth-141,23);
        }
    }

    void paintGraph(juce::Graphics& g) {
        g.setColour(panel);
        g.fillRoundedRectangle(graph.toFloat(),5.f);
        auto area=graph.reduced(38,24);
        area.removeFromRight(68);
        const auto xFor=[&](double hz) {
            return float(area.getX()+area.getWidth()*std::log10(hz/20.0)/3.0);
        };
        const auto yFor=[&](double db) {
            return float(area.getY()+area.getHeight()*(18.0-juce::jlimit(-42.,18.,db))/60.0);
        };
        g.setFont(juce::FontOptions(10.f));
        for (int db : {-42,-30,-18,-6,6,18}) {
            const float y=yFor(db);
            g.setColour(textColour.withAlpha(.12f));
            g.drawHorizontalLine(int(y),float(area.getX()),float(area.getRight()));
            g.setColour(textColour.withAlpha(.75f));
            g.drawText(juce::String(db),graph.getX()+4,int(y)-7,29,14,juce::Justification::centredRight);
        }
        for (int hz : {20,50,100,200,500,1000,2000,5000,10000,20000}) {
            const float x=xFor(hz);
            g.setColour(textColour.withAlpha(.12f));
            g.drawVerticalLine(int(x),float(area.getY()),float(area.getBottom()));
            g.setColour(textColour.withAlpha(.75f));
            g.drawText(hz>=1000?juce::String(hz/1000)+"k":juce::String(hz),
                int(x)-17,area.getBottom()+4,34,15,juce::Justification::centred);
        }
        const auto& p=profiles[processor.selected()];
        const double sr=juce::jmax(44100.,processor.getSampleRate());
        const auto f=response(p,params,sr);
        juce::Path curve;
        for (int i=0;i<=200;++i) {
            const double hz=20.*std::pow(1000.,i/200.);
            const auto z=std::polar(1.,-juce::MathConstants<double>::twoPi*hz/sr);
            const auto z2=z*z;
            const auto mag=[&](const Coeff& c) {
                return std::abs((double(c[0])+double(c[1])*z+double(c[2])*z2)
                    /(double(c[3])+double(c[4])*z+double(c[5])*z2));
            };
            const double gain=mag(f.hp)*mag(f.lp)*mag(f.bell)*mag(f.bassEq)*mag(f.outHp)*mag(f.outLp)
                * f.distanceGain;
            const float x=xFor(hz), y=yFor(20.*std::log10(juce::jmax(.00001,gain)));
            if (i==0) curve.startNewSubPath(x,y); else curve.lineTo(x,y);
        }
        g.setColour(accent);
        g.strokePath(curve,juce::PathStrokeType(1.8f));
        g.setColour(textColour.withAlpha(.7f));
        g.drawText("Estimated response",graph.getX()+8,graph.getY()+4,140,15,juce::Justification::centredLeft);
        meter(g,graph.getRight()-87,area,"IN",processor.inputPeak.load());
        meter(g,graph.getRight()-45,area,"OUT",processor.outputPeak.load());
    }
    void meter(juce::Graphics& g,int x,juce::Rectangle<int> area,const char* label,float peak) {
        const float db=juce::Decibels::gainToDecibels(peak,-100.f);
        const int h=juce::roundToInt(area.getHeight()*juce::jlimit(0.f,1.f,(db+60.f)/60.f));
        g.setColour(textColour.withAlpha(.16f));
        g.fillRect(x+18,area.getY(),5,area.getHeight());
        g.setColour(peak>.96f?accent:juce::Colour(0xff7baf9b));
        g.fillRect(x+18,area.getBottom()-h,5,h);
        g.setColour(textColour.withAlpha(.65f));
        g.drawText(label,x,area.getY()-19,41,15,juce::Justification::centred);
        const auto reading=db<=-100.f ? juce::String::charToString(0x2212)+juce::String::charToString(0x221e)
                                       : juce::String(db,1);
        g.drawText(reading,x,area.getBottom()+4,41,15,juce::Justification::centred);
        g.drawText("dBFS",x,area.getBottom()+15,41,9,juce::Justification::centred);
    }
    Processor& processor;
    EditorTheme theme;
    juce::PropertiesFile prefs;
    juce::Array<int> recent;
    std::array<juce::Slider,count> knobs;
    std::array<juce::Label,count> labels;
    std::array<std::unique_ptr<Attachment>,count> attachments;
    juce::TextButton ag,advancedButton,previous,next,menu,fx;
    IconButton mode{IconButton::Icon::theme},power{IconButton::Icon::power},dice{IconButton::Icon::dice};
    juce::Label description,fxHeading;

    juce::TooltipWindow tooltips{this,600};
    juce::Rectangle<int> graph;
    juce::Colour background,panel,textColour,accent;
    Values params{};
    int displayed=-1;
    bool light=false,displayedAdvanced=false;
};

juce::AudioProcessorEditor* Processor::createEditor() { return new Editor(*this); }
} // namespace

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }

#if LARP_SMOKE_CHECKS
int runSmokeChecks() {
    juce::ScopedJuceInitialiser_GUI initialise;
    Processor processor;
    juce::MidiBuffer midi;
    for (double rate : {44100., 48000., 96000., 192000.}) {
        for (int channels : {1, 2}) {
            const auto layout=channels==1?juce::AudioChannelSet::mono():juce::AudioChannelSet::stereo();
            if (!processor.setBusesLayout({{layout},{layout}})) return 1;
            for (int profile=0;profile<profileCount;++profile) {
                processor.set(simulator,float(profile));
                processor.set(quality,profile==0?85.f:profile%2?0.f:100.f);
                processor.set(drive,profile==0?controls[drive].initial:100.f);
                processor.set(distance,profile==0?controls[distance].initial:55.f);
                processor.set(noise,profile==0?controls[noise].initial:40.f);
                processor.set(studio,float(profile%2));
                processor.prepareToPlay(rate,1023);
                double error=0;
                for (int length : {1,127,511,1023,333}) {
                    juce::AudioBuffer<float> buffer(channels,length);
                    for (int c=0;c<channels;++c)
                        for (int i=0;i<length;++i)
                            buffer.setSample(c,i,float(.45*std::sin(i*502.65/rate)+.19*std::sin(i*13900./rate)));
                    auto original=juce::AudioBuffer<float>(buffer);
                    processor.processBlock(buffer,midi);
                    for (int c=0;c<channels;++c)
                        for (int i=0;i<length;++i) {
                            const auto y=buffer.getSample(c,i);
                            if (!std::isfinite(y) || std::abs(y)>1.01f) return 2;
                            error+=std::abs(y-original.getSample(c,i));
                        }
                }
                if (profile!=0 && error<.01) return 3;
                if (profile==0 && error>.001) return 4;
            }
        }
    }
    processor.set(bypass,1);
    juce::MemoryBlock state;
    processor.getStateInformation(state);
    Processor copy;
    copy.setStateInformation(state.getData(),int(state.getSize()));
    if (copy.selected()!=processor.selected() || copy.values()[bypass]!=1.f) return 5;
    copy.prepareToPlay(48000,17);
    juce::AudioBuffer<float> buffer(2,17);
    for (int c=0;c<2;++c) for (int i=0;i<17;++i) buffer.setSample(c,i,.125f);
    copy.processBlock(buffer,midi);
    if (buffer.getMagnitude(0,17)!=.125f) return 6;
    std::unique_ptr<juce::AudioProcessorEditor> editor(copy.createEditor());
    if (editor->getWidth()<640 || editor->getHeight()<489) return 7;

    Processor effects;
    const auto renderImpulse=[&](bool effectsOff) {
        effects.set(fxOff,effectsOff ? 1.f : 0.f);
        effects.prepareToPlay(48000,256);
        juce::AudioBuffer<float> block(2,256);
        double difference=0;
        for (int i=0;i<64;++i) {
            block.clear();
            if (i==0) block.setSample(0,0,.5f);
            effects.processBlock(block,midi);
            for (int n=1;n<256;++n) difference+=std::abs(block.getSample(0,n));
        }
        return difference;
    };
    juce::AudioBuffer<float> tone(2,8192);
    for (int i=0;i<tone.getNumSamples();++i) {
        const float t=float(i)/48000.f;
        const float x=.35f*std::sin(juce::MathConstants<float>::twoPi*80.f*t)
            +.2f*std::sin(juce::MathConstants<float>::twoPi*6500.f*t);
        for (int ch=0;ch<2;++ch) tone.setSample(ch,i,x);
    }
    for (const int i : {quality,drive,bass,distance,noise,resonance,reflections,rattle,generations,instability}) {
        effects.set(i,i==quality?15.f:controls[i].max);
        effects.prepareToPlay(48000,tone.getNumSamples());
        juce::AudioBuffer<float> processed(tone);
        effects.processBlock(processed,midi);
        double error=0;
        for (int sample=0;sample<tone.getNumSamples();++sample)
            error+=std::abs(processed.getSample(0,sample)-tone.getSample(0,sample));
        if (error<.01) return 20+i;
        effects.set(i,controls[i].initial);
    }
    for (int i=fxReverb;i<=fxDelay;++i) {
        effects.set(i,100.f);
        if (renderImpulse(false)<.01 || renderImpulse(true)>.00001) return 8;
        effects.set(i,-1.f);
    }
    const auto nightclub=std::find_if(std::begin(profiles),std::end(profiles),
        [](const Profile& profile) { return std::strcmp(profile.name,"Nightclub")==0; });
    if (nightclub==std::end(profiles)) return 9;
    effects.select(int(nightclub-std::begin(profiles)));
    const double withFx=renderImpulse(false), withoutFx=renderImpulse(true);
    if (std::abs(withFx-withoutFx)<.01) return 10;
    effects.set(fxDelay,38.f);
    effects.getStateInformation(state);
    copy.setStateInformation(state.getData(),int(state.getSize()));
    if (copy.values()[fxOff]!=1.f || copy.values()[fxDelay]!=38.f) return 11;
    effects.set(width,65.f);
    effects.select(0);
    if (effects.values()[width]!=100.f) return 12;
    effects.getStateInformation(state);
    copy.setStateInformation(state.getData(),int(state.getSize()));
    copy.select(int(nightclub-std::begin(profiles)));
    if (copy.values()[width]!=65.f || copy.values()[fxDelay]!=38.f) return 13;
    return 0;
}
#endif




