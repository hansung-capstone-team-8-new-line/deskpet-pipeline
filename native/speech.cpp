#include "runtime.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <unordered_map>
#include <utility>
#ifdef DESKPET_SPEECH
#include "sherpa-onnx/c-api/c-api.h"
#include "onnxruntime_cxx_api.h"
#endif
namespace {
std::string trim_whitespace(const std::string &s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}
std::string join_tokens(const char *const *tokens_arr, int32_t count, const char *fallback) {
    if (tokens_arr && count > 0) {
        std::string joined;
        for (int32_t i = 0; i < count; ++i) {
            if (!tokens_arr[i]) continue;
            std::string tok(tokens_arr[i]);
            for (size_t pos = 0; (pos = tok.find("\xe2\x96\x81", pos)) != std::string::npos;) {
                tok.replace(pos, 3, " ");
                pos += 1;
            }
            joined += tok;
        }
        std::string trimmed = trim_whitespace(joined);
        if (!trimmed.empty()) return trimmed;
    }
    return fallback ? trim_whitespace(fallback) : std::string();
}

#ifdef DESKPET_SPEECH
// Korean streaming Zipformer transducer (sherpa-onnx online recognizer).
// Frames arrive per sessionId while the user speaks; action "end" flushes a 0.8s tail.
class ZipformerModel final : public Model {
    const SherpaOnnxOnlineRecognizer *online_rec=nullptr;
    std::unordered_map<std::string, const SherpaOnnxOnlineStream *> streams;
public:
    explicit ZipformerModel(const json &c):Model(c) {
        std::string dev=c.at("device").get<std::string>();
        require(dev=="cpu"||dev=="cuda"||dev=="metal"||dev=="coreml","STT_DEVICE_UNSUPPORTED");
        std::string encoder=path("encoder");
        std::string decoder=path("decoder");
        std::string joiner=path("joiner");
        std::string tokens=path("tokens");
        std::string provider=(dev=="cuda")?"cuda":(dev=="metal"||dev=="coreml")?"coreml":"cpu";
        SherpaOnnxOnlineRecognizerConfig cfg{};
        std::memset(&cfg,0,sizeof(cfg));
        cfg.feat_config.sample_rate=16000;
        cfg.feat_config.feature_dim=80;
        cfg.decoding_method="greedy_search";
        cfg.model_config.num_threads=c.value("threads",4);
        cfg.model_config.debug=0;
        cfg.model_config.provider=provider.c_str();
        cfg.model_config.tokens=tokens.c_str();
        cfg.model_config.transducer.encoder=encoder.c_str();
        cfg.model_config.transducer.decoder=decoder.c_str();
        cfg.model_config.transducer.joiner=joiner.c_str();
        online_rec=SherpaOnnxCreateOnlineRecognizer(&cfg);
        require(online_rec,"STT_LOAD_FAILED");
    }
    ~ZipformerModel() {
        stop();
        for (auto &kv : streams) {
            if (kv.second) SherpaOnnxDestroyOnlineStream(kv.second);
        }
        streams.clear();
        if(online_rec) SherpaOnnxDestroyOnlineRecognizer(online_rec);
    }
    json infer(Job &job) override {
        require(!job.cancelled.load(),"CANCELLED");
        if(job.input.contains("sessionId") && job.input["sessionId"].is_string()) {
            std::string sid=job.input.at("sessionId").get<std::string>();
            std::string action=job.input.value("action",std::string("end"));
            if(action=="cancel") {
                auto it=streams.find(sid);
                if(it!=streams.end()) {
                    if(it->second) SherpaOnnxDestroyOnlineStream(it->second);
                    streams.erase(it);
                }
                return {{"text",""},{"confidence",0.0}};
            }
            const SherpaOnnxOnlineStream *stream=nullptr;
            auto it=streams.find(sid);
            if(it!=streams.end()) {
                stream=it->second;
            } else {
                stream=SherpaOnnxCreateOnlineStream(online_rec);
                require(stream,"STT_STREAM_FAILED");
                streams[sid]=stream;
            }
            std::string b64=job.input.value("pcm",std::string());
            if(!b64.empty()) {
                auto pcm=decode_pcm(b64);
                require(pcm.size()<=480000,"STT_AUDIO_LIMIT");
                if(!pcm.empty()) {
                    SherpaOnnxOnlineStreamAcceptWaveform(stream,16000,pcm.data(),static_cast<int32_t>(pcm.size()));
                }
            }
            if(action=="end") {
                std::vector<float> tail(12800,0.0f); // 0.8s tail flush so the final chunk-64 flushes completely
                SherpaOnnxOnlineStreamAcceptWaveform(stream,16000,tail.data(),static_cast<int32_t>(tail.size()));
                SherpaOnnxOnlineStreamInputFinished(stream);
            }
            while(SherpaOnnxIsOnlineStreamReady(online_rec,stream)) {
                require(!job.cancelled.load(),"CANCELLED");
                SherpaOnnxDecodeOnlineStream(online_rec,stream);
            }
            const SherpaOnnxOnlineRecognizerResult *r=SherpaOnnxGetOnlineStreamResult(online_rec,stream);
            std::string text;
            if(r) {
                text=join_tokens(r->tokens_arr,r->count,r->text);
                SherpaOnnxDestroyOnlineRecognizerResult(r);
            }
            if(action=="end") {
                SherpaOnnxDestroyOnlineStream(stream);
                streams.erase(sid);
            }
            double confidence=text.empty()?0.0:1.0;
            return {{"text",text},{"confidence",confidence}};
        }
        auto pcm=decode_pcm(job.input.at("pcm"));
        require(!pcm.empty()&&pcm.size()<=480000,"STT_AUDIO_LIMIT");
        require(!job.cancelled.load(),"CANCELLED");
        // Whole utterance in one call (no sessionId).
        struct OnlineGuard {
            const SherpaOnnxOnlineStream *s=nullptr;
            const SherpaOnnxOnlineRecognizerResult *r=nullptr;
            ~OnlineGuard() {
                if(r) SherpaOnnxDestroyOnlineRecognizerResult(r);
                if(s) SherpaOnnxDestroyOnlineStream(s);
            }
        } guard;
        guard.s=SherpaOnnxCreateOnlineStream(online_rec);
        require(guard.s,"STT_STREAM_FAILED");
        SherpaOnnxOnlineStreamAcceptWaveform(guard.s,16000,pcm.data(),static_cast<int32_t>(pcm.size()));
        // Pad 0.8s tail silence so the final causal chunk (e.g. chunk-64) flushes completely.
        std::vector<float> tail(12800,0.0f);
        SherpaOnnxOnlineStreamAcceptWaveform(guard.s,16000,tail.data(),static_cast<int32_t>(tail.size()));
        SherpaOnnxOnlineStreamInputFinished(guard.s);
        while(SherpaOnnxIsOnlineStreamReady(online_rec,guard.s)) {
            require(!job.cancelled.load(),"CANCELLED");
            SherpaOnnxDecodeOnlineStream(online_rec,guard.s);
        }
        guard.r=SherpaOnnxGetOnlineStreamResult(online_rec,guard.s);
        require(guard.r,"STT_INFERENCE_FAILED");
        std::string text=join_tokens(guard.r->tokens_arr,guard.r->count,guard.r->text);
        double confidence=text.empty()?0.0:1.0;
        return {{"text",text},{"confidence",confidence}};
    }
};

class VADModel final : public Model {
    const SherpaOnnxVoiceActivityDetector *vad=nullptr;
    bool speaking=false;
public:
    explicit VADModel(const json &c):Model(c) {
        std::string dev=c.at("device").get<std::string>();
        require(dev=="cpu"||dev=="cuda"||dev=="metal"||dev=="coreml","VAD_DEVICE_UNSUPPORTED");
        std::string provider=(dev=="cuda")?"cuda":(dev=="metal"||dev=="coreml")?"coreml":"cpu";
        auto file=path("model");SherpaOnnxVadModelConfig cfg{};cfg.silero_vad.model=file.c_str();
        cfg.silero_vad.threshold=c.value("threshold",0.5f);cfg.silero_vad.min_silence_duration=c.value("minSilenceDuration",0.3f);cfg.silero_vad.min_speech_duration=c.value("minSpeechDuration",0.08f);
        cfg.silero_vad.window_size=512;cfg.silero_vad.max_speech_duration=29;cfg.sample_rate=16000;
        cfg.num_threads=1;cfg.provider=provider.c_str();vad=SherpaOnnxCreateVoiceActivityDetector(&cfg,30);
        require(vad,"VAD_LOAD_FAILED");
    }
    ~VADModel(){stop();if(vad)SherpaOnnxDestroyVoiceActivityDetector(vad);}
    json infer(Job &job) override {
        if(job.input.value("reset",false)){SherpaOnnxVoiceActivityDetectorReset(vad);speaking=false;return {{"activity","silence"}};}
        auto pcm=decode_pcm(job.input.at("pcm"));SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad,pcm.data(),int(pcm.size()));
        bool now=SherpaOnnxVoiceActivityDetectorDetected(vad);std::string activity=now?"speech":speaking?"end":"silence";speaking=now;
        SherpaOnnxVoiceActivityDetectorClear(vad);return {{"activity",activity}};
    }
};
static std::string read_text_file(const std::string &path) {
    std::ifstream f(path,std::ios::binary);
    require(bool(f),"FILE_NOT_FOUND: "+path);
    return std::string(std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>());
}
static bool speech_file_exists(const std::string &path) {
    if(path.empty()) return false;
    std::ifstream f(path,std::ios::binary);
    return f.good();
}
static std::string swap_suffix(const std::string &path,const std::string &from,const std::string &to) {
    if(path.size()>=from.size()&&path.compare(path.size()-from.size(),from.size(),from)==0) {
        return path.substr(0,path.size()-from.size())+to;
    }
    return path+to;
}
static std::string parent_dir(const std::string &path) {
    auto pos=path.find_last_of('/');
    return pos==std::string::npos?".":path.substr(0,pos);
}
struct OrtModule {
    Ort::Session session{nullptr};
    std::vector<std::string> in_names, out_names;
    std::vector<const char *> in_cstrs, out_cstrs;
    std::unordered_map<std::string,size_t> in_idx, out_idx;
    std::vector<ONNXTensorElementDataType> in_dtypes, out_dtypes;
    std::vector<std::vector<int64_t>> in_shapes, out_shapes;

    static Ort::Session create_session(Ort::Env &env,const std::string &onnx_path,const std::string &device,int threads) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#if defined(__APPLE__)
        options.DisableMemPattern();
        options.AddConfigEntry("session.memory.enable_memory_arena_shrinkage", "cpu:0");
#endif
        if(device=="cuda") {
            OrtCUDAProviderOptions cuda_opts{};
            cuda_opts.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;
            options.AppendExecutionProvider_CUDA(cuda_opts);
        }
#if defined(__APPLE__)
        else if(device=="metal"||device=="coreml") {
            options.AppendExecutionProvider("CoreML",{
                {"ModelFormat","MLProgram"},
                {"MLComputeUnits","CPUAndGPU"},
                {"AllowLowPrecisionAccumulationOnGPU","1"}
            });
        }
#endif
        return Ort::Session(env,onnx_path.c_str(),options);
    }

    void load(Ort::Env &env,const std::string &configured_path,const std::string &device,int threads) {
        std::string onnx_path=configured_path;
        if(configured_path.size()>=7&&configured_path.compare(configured_path.size()-7,7,".engine")==0) {
            std::string cand=swap_suffix(configured_path,".engine",".onnx");
            if(speech_file_exists(cand)) onnx_path=cand;
        }
        require(speech_file_exists(onnx_path),"TTS_MODEL_MISSING: "+configured_path);

        session=create_session(env,onnx_path,device,threads);

        Ort::AllocatorWithDefaultOptions allocator;
        size_t n_in=session.GetInputCount();
        in_names.reserve(n_in); in_cstrs.reserve(n_in); in_dtypes.reserve(n_in); in_shapes.reserve(n_in);
        for(size_t i=0;i<n_in;++i) {
            in_names.emplace_back(session.GetInputNameAllocated(i,allocator).get());
            in_idx[in_names.back()]=i;
            auto ti=session.GetInputTypeInfo(i);
            auto info=ti.GetTensorTypeAndShapeInfo();
            in_dtypes.push_back(info.GetElementType());
            in_shapes.push_back(info.GetShape());
        }
        for(const auto &name:in_names) in_cstrs.push_back(name.c_str());

        size_t n_out=session.GetOutputCount();
        out_names.reserve(n_out); out_cstrs.reserve(n_out); out_dtypes.reserve(n_out); out_shapes.reserve(n_out);
        for(size_t i=0;i<n_out;++i) {
            out_names.emplace_back(session.GetOutputNameAllocated(i,allocator).get());
            out_idx[out_names.back()]=i;
            auto to=session.GetOutputTypeInfo(i);
            auto info=to.GetTensorTypeAndShapeInfo();
            out_dtypes.push_back(info.GetElementType());
            out_shapes.push_back(info.GetShape());
        }
        for(const auto &name:out_names) out_cstrs.push_back(name.c_str());
    }

    size_t require_input(const std::string &name) const {
        auto it=in_idx.find(name);
        require(it!=in_idx.end(),"TTS_ORT_MISSING_INPUT: "+name);
        return it->second;
    }
    size_t require_output(const std::string &name) const {
        auto it=out_idx.find(name);
        require(it!=out_idx.end(),"TTS_ORT_MISSING_OUTPUT: "+name);
        return it->second;
    }

    static Ort::Value make_int_tensor(const OrtMemoryInfo *mem,ONNXTensorElementDataType dt,
                                      const std::vector<int64_t> &shape,const std::vector<int64_t> &vals,
                                      std::vector<std::vector<int32_t>> &i32_scratch) {
        if(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            return Ort::Value::CreateTensor<int64_t>(mem,const_cast<int64_t *>(vals.data()),vals.size(),shape.data(),shape.size());
        }
        require(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,"TTS_UNEXPECTED_INT_DTYPE");
        i32_scratch.emplace_back(vals.size());
        auto &buf=i32_scratch.back();
        for(size_t i=0;i<vals.size();++i) buf[i]=static_cast<int32_t>(vals[i]);
        return Ort::Value::CreateTensor<int32_t>(mem,buf.data(),buf.size(),shape.data(),shape.size());
    }

    static Ort::Value make_float_tensor(const OrtMemoryInfo *mem,ONNXTensorElementDataType dt,
                                        const std::vector<int64_t> &shape,const std::vector<float> &vals,
                                        std::vector<std::vector<Ort::Float16_t>> &f16_scratch) {
        if(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            return Ort::Value::CreateTensor<float>(mem,const_cast<float *>(vals.data()),vals.size(),shape.data(),shape.size());
        }
        require(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,"TTS_UNEXPECTED_FLOAT_DTYPE");
        f16_scratch.emplace_back(vals.size());
        auto &buf=f16_scratch.back();
        for(size_t i=0;i<vals.size();++i) buf[i]=Ort::Float16_t(vals[i]);
        return Ort::Value::CreateTensor<Ort::Float16_t>(mem,buf.data(),buf.size(),shape.data(),shape.size());
    }

    static std::vector<float> read_floats(const Ort::Value &val,std::vector<int64_t> *out_shape=nullptr) {
        auto info=val.GetTensorTypeAndShapeInfo();
        auto shape=info.GetShape();
        if(out_shape) *out_shape=shape;
        size_t n=info.GetElementCount();
        std::vector<float> out(n);
        if(n==0) return out;
        auto dt=info.GetElementType();
        if(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const float *src=val.GetTensorData<float>();
            std::memcpy(out.data(),src,n*sizeof(float));
        } else {
            require(dt==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,"TTS_UNEXPECTED_OUT_DTYPE");
            const Ort::Float16_t *src=val.GetTensorData<Ort::Float16_t>();
            for(size_t i=0;i<n;++i) out[i]=static_cast<float>(src[i]);
        }
        return out;
    }

    std::vector<Ort::Value> make_input_slots() const {
        std::vector<Ort::Value> slots;
        slots.reserve(in_names.size());
        for(size_t i=0;i<in_names.size();++i) slots.emplace_back(nullptr);
        return slots;
    }

    std::vector<Ort::Value> run_all(const std::vector<Ort::Value> &inputs) {
        return session.Run(Ort::RunOptions{nullptr},in_cstrs.data(),inputs.data(),inputs.size(),
                           out_cstrs.data(),out_cstrs.size());
    }
};

class MeloTTSOnnxModel final : public Model {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"deskpet_melo_tts"};
    OrtModule melo;
    OrtModule bert;
    bool has_bert=false;
    json bert_vocab;
    std::unordered_map<std::string,int64_t> sym_to_id;
    int64_t pad_id=0;
    int64_t kr_lang_id=4;
    int64_t kr_tone_start=11;
    int sample_rate=44100;

    static void append_utf8(uint32_t cp,std::string &out) {
        if(cp<0x80) out.push_back(static_cast<char>(cp));
        else if(cp<0x800) {
            out.push_back(static_cast<char>(0xC0|(cp>>6)));
            out.push_back(static_cast<char>(0x80|(cp&0x3F)));
        } else if(cp<0x10000) {
            out.push_back(static_cast<char>(0xE0|(cp>>12)));
            out.push_back(static_cast<char>(0x80|((cp>>6)&0x3F)));
            out.push_back(static_cast<char>(0x80|(cp&0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0|(cp>>18)));
            out.push_back(static_cast<char>(0x80|((cp>>12)&0x3F)));
            out.push_back(static_cast<char>(0x80|((cp>>6)&0x3F)));
            out.push_back(static_cast<char>(0x80|(cp&0x3F)));
        }
    }

    static std::vector<uint32_t> utf8_to_cps(const std::string &s) {
        std::vector<uint32_t> cps;
        for(size_t i=0;i<s.size();) {
            unsigned char c=static_cast<unsigned char>(s[i]);
            if((c&0x80)==0) { cps.push_back(c); i+=1; }
            else if((c&0xE0)==0xC0&&i+1<s.size()) {
                cps.push_back(((c&0x1F)<<6)|(static_cast<unsigned char>(s[i+1])&0x3F)); i+=2;
            } else if((c&0xF0)==0xE0&&i+2<s.size()) {
                cps.push_back(((c&0x0F)<<12)|((static_cast<unsigned char>(s[i+1])&0x3F)<<6)|(static_cast<unsigned char>(s[i+2])&0x3F)); i+=3;
            } else if((c&0xF8)==0xF0&&i+3<s.size()) {
                cps.push_back(((c&0x07)<<18)|((static_cast<unsigned char>(s[i+1])&0x3F)<<12)|((static_cast<unsigned char>(s[i+2])&0x3F)<<6)|(static_cast<unsigned char>(s[i+3])&0x3F)); i+=4;
            } else { i+=1; }
        }
        return cps;
    }

    static std::string int_to_sino_korean(uint64_t n) {
        if(n==0) return "영";
        static const char *digits[]={"","일","이","삼","사","오","육","칠","팔","구"};
        static const char *small_u[]={"","십","백","천"};
        static const char *big_u[]={"","만","억","조"};
        std::string res;
        int group=0;
        while(n>0) {
            uint64_t chunk=n%10000;
            n/=10000;
            if(chunk>0) {
                std::string part;
                for(int i=3;i>=0;--i) {
                    int div=1; for(int k=0;k<i;++k) div*=10;
                    int d=static_cast<int>((chunk/div)%10);
                    if(d==0) continue;
                    if(!(d==1&&i>0)) part+=digits[d];
                    part+=small_u[i];
                }
                if(chunk==1&&group==1&&n==0) part="";
                res=part+big_u[group]+res;
            }
            ++group;
        }
        return res;
    }

    static std::string normalize_korean_text(const std::string &input) {
        static const char *alpha_ko[]={
            "에이","비","씨","디","이","에프","지","에이치","아이","제이","케이","엘","엠",
            "엔","오","피","큐","알","에스","티","유","브이","더블유","엑스","와이","지"
        };
        std::string out;
        for(size_t i=0;i<input.size();) {
            unsigned char c=static_cast<unsigned char>(input[i]);
            if(std::isdigit(c)) {
                size_t j=i;
                while(j<input.size()&&std::isdigit(static_cast<unsigned char>(input[j]))) ++j;
                std::string num=input.substr(i,j-i);
                if(num.size()<=12&&!(num.size()>1&&num[0]=='0')) {
                    out+=int_to_sino_korean(std::stoull(num));
                } else {
                    static const char *dko[]={"영","일","이","삼","사","오","육","칠","팔","구"};
                    for(char ch:num) out+=dko[ch-'0'];
                }
                i=j;
            } else if(std::isalpha(c)) {
                char up=static_cast<char>(std::toupper(c));
                if(up>='A'&&up<='Z') out+=alpha_ko[up-'A'];
                ++i;
            } else {
                out.push_back(input[i]);
                ++i;
            }
        }
        return out;
    }

    struct Syllable { int L, V, T; };

    static uint32_t neutralize_coda_cp(int t) {
        // Map Hangul Jongseong (1..27) to 7 representative coda Jamo in symbols.json.
        switch(t) {
            case 1: case 2: case 3: case 24: return 0x11A8; // ᆨ
            case 4: case 5: case 6: return 0x11AB;          // ᆫ
            case 7: case 19: case 20: case 22: case 23: case 25: case 27: return 0x11AE; // ᆮ
            case 8: case 9: case 12: case 13: case 14: case 15: return 0x11AF;          // ᆯ
            case 10: case 16: return 0x11B7;                // ᆷ
            case 11: case 17: case 18: case 26: return 0x11B8; // ᆸ
            case 21: return 0x11BC;                         // ᆼ
            default: return 0;
        }
    }

    static int coda_to_choseong(int t) {
        // Returns Choseong index (0..18) when single/second coda liaises to ㅇ, else -1.
        switch(t) {
            case 1: return 0; case 2: return 1; case 4: return 2; case 7: return 3;
            case 8: return 5; case 16: return 6; case 17: return 7; case 19: return 9;
            case 20: return 10; case 22: return 12; case 23: return 14; case 24: return 15;
            case 25: return 16; case 26: return 17; default: return -1;
        }
    }

    static void apply_korean_phonology(std::vector<Syllable> &s) {
        for(size_t i=0;i+1<s.size();++i) {
            int &t1=s[i].T;
            int &l2=s[i+1].L;
            int v2=s[i+1].V;
            if(t1==0) continue;

            // 1) Palatalization (ㄷ/ㅌ + 이 -> ㅈ/ㅊ)
            if((t1==7||t1==25)&&l2==11&&(v2==20||v2==2||v2==6||v2==12||v2==17)) {
                l2=(t1==7)?12:14;
                t1=0;
                continue;
            }
            // 2) Aspiration with ㅎ
            if((t1==27||t1==6||t1==15)&&(l2==0||l2==3||l2==12)) {
                l2=(l2==0)?15:(l2==3)?16:14;
                t1=(t1==6)?4:(t1==15)?8:0;
                continue;
            }
            if(l2==18&&(t1==1||t1==24||t1==7||t1==17||t1==22||t1==23)) {
                l2=(t1==1||t1==24)?15:(t1==7)?16:(t1==17)?17:14;
                t1=0;
                continue;
            }
            // 3) Liaison before ㅇ (L2 == 11)
            if(l2==11) {
                if(t1==27) { t1=0; continue; } // ㅎ-deletion
                if(t1==3) { t1=1; l2=10; continue; }      // ㄳ -> ㄱ+ㅆ
                if(t1==5) { t1=4; l2=12; continue; }      // ㄵ -> ㄴ+ㅈ
                if(t1==6) { t1=4; continue; }             // ㄶ -> ㄴ
                if(t1==9) { t1=8; l2=0; continue; }       // ㄺ -> ㄹ+ㄱ
                if(t1==10) { t1=8; l2=6; continue; }      // ㄻ -> ㄹ+ㅁ
                if(t1==11) { t1=8; l2=7; continue; }      // ㄼ -> ㄹ+ㅂ
                if(t1==12) { t1=8; l2=10; continue; }     // ㄽ -> ㄹ+ㅆ
                if(t1==13) { t1=8; l2=16; continue; }     // ㄾ -> ㄹ+ㅌ
                if(t1==14) { t1=8; l2=17; continue; }     // ㄿ -> ㄹ+ㅍ
                if(t1==15) { t1=8; continue; }            // ㅀ -> ㄹ
                if(t1==18) { t1=17; l2=10; continue; }    // ㅄ -> ㅂ+ㅆ
                int moved=coda_to_choseong(t1);
                if(moved>=0) { l2=moved; t1=0; continue; }
            }
            // 4) Liquidization (ㄴ+ㄹ / ㄹ+ㄴ -> ㄹ+ㄹ)
            if(t1==4&&l2==5) { t1=8; continue; }
            if((t1==8||t1==15)&&l2==2) { l2=5; if(t1==15) t1=8; continue; }
            // 5) Nasalization
            bool stop_k=(t1==1||t1==2||t1==3||t1==9||t1==24);
            bool stop_t=(t1==7||t1==19||t1==20||t1==22||t1==23||t1==25||t1==27);
            bool stop_p=(t1==11||t1==14||t1==17||t1==18||t1==26);
            if(l2==2||l2==6) {
                if(stop_k) { t1=21; continue; }
                if(stop_t) { t1=4; continue; }
                if(stop_p) { t1=16; continue; }
            }
            if(l2==5) {
                if(t1==16||t1==21) { l2=2; continue; }
                if(stop_k) { t1=21; l2=2; continue; }
                if(stop_p) { t1=16; l2=2; continue; }
            }
            // 6) Tensification after obstruent codas
            if(stop_k||stop_t||stop_p) {
                if(l2==0) l2=1;
                else if(l2==3) l2=4;
                else if(l2==7) l2=8;
                else if(l2==9) l2=10;
                else if(l2==12) l2=13;
            }
        }
    }

    std::vector<int64_t> korean_text_to_phone_ids(const std::string &raw_text,
                                                  std::vector<std::pair<std::string,int>> *word_phones=nullptr) const {
        std::string text=normalize_korean_text(raw_text);
        auto cps=utf8_to_cps(text);
        std::vector<int64_t> phones;

        auto push_sym=[&](const std::string &sym) -> bool {
            auto it=sym_to_id.find(sym);
            if(it==sym_to_id.end()) return false;
            phones.push_back(it->second);
            return true;
        };

        for(size_t i=0;i<cps.size();) {
            uint32_t cp=cps[i];
            if(cp>=0xAC00&&cp<=0xD7A3) {
                std::vector<Syllable> run;
                std::string run_utf8;
                while(i<cps.size()&&cps[i]>=0xAC00&&cps[i]<=0xD7A3) {
                    uint32_t idx=cps[i]-0xAC00;
                    int l=static_cast<int>(idx/(21*28));
                    int v=static_cast<int>((idx%(21*28))/28);
                    int t=static_cast<int>(idx%28);
                    run.push_back({l,v,t});
                    append_utf8(cps[i],run_utf8);
                    ++i;
                }
                apply_korean_phonology(run);
                size_t before=phones.size();
                for(const auto &sy:run) {
                    std::string sj;
                    append_utf8(0x1100+static_cast<uint32_t>(sy.L),sj); push_sym(sj);
                    sj.clear(); append_utf8(0x1161+static_cast<uint32_t>(sy.V),sj); push_sym(sj);
                    if(sy.T>0) {
                        uint32_t ccp=neutralize_coda_cp(sy.T);
                        if(ccp) { sj.clear(); append_utf8(ccp,sj); push_sym(sj); }
                    }
                }
                if(word_phones) word_phones->emplace_back(run_utf8,static_cast<int>(phones.size()-before));
            } else {
                std::string ch;
                append_utf8(cp,ch);
                if(cp==' '||cp=='\t'||cp=='\n'||cp=='\r') {
                    // Preserve word spacing pause when consecutive.
                    if(!phones.empty()&&sym_to_id.count("SP")&&phones.back()!=sym_to_id.at("SP")) {
                        // MeloTTS uses SP or inter-word punctuation; keep minimal boundary.
                    }
                } else if(ch=="."||ch==","||ch=="!"||ch=="?"||ch=="-"||ch=="…") {
                    size_t before=phones.size();
                    if(push_sym(ch)&&word_phones) word_phones->emplace_back(ch,static_cast<int>(phones.size()-before));
                } else if(cp==':'||cp==';') {
                    size_t before=phones.size();
                    if(push_sym(",")&&word_phones) word_phones->emplace_back(",",static_cast<int>(phones.size()-before));
                }
                ++i;
            }
        }
        return phones;
    }

    std::vector<float> compute_korean_bert(const std::string &text,int64_t total_phones) {
        std::vector<float> out(static_cast<size_t>(768*total_phones),0.0f);
        if(!has_bert||total_phones<=0) return out;
        // Run Korean BERT WordPiece + distribute across phones when optional BERT ONNX is supplied.
        std::vector<std::pair<std::string,int>> wp;
        auto raw_phones=korean_text_to_phone_ids(text,&wp);
        if(wp.empty()||raw_phones.empty()) return out;

        std::vector<int64_t> input_ids;
        std::vector<int> token_phone_counts;
        int64_t cls_id=bert_vocab.value("[CLS]",int64_t(2));
        int64_t sep_id=bert_vocab.value("[SEP]",int64_t(3));
        int64_t unk_id=bert_vocab.value("[UNK]",int64_t(1));
        input_ids.push_back(cls_id);
        token_phone_counts.push_back(3); // blank + "_" boundary + blank (word2ph[0]*2+1)

        for(const auto &item:wp) {
            auto cps=utf8_to_cps(item.first);
            std::vector<std::string> parts;
            for(uint32_t c:cps) { std::string s; append_utf8(c,s); parts.push_back(s); }
            std::vector<int64_t> sub_ids;
            size_t pos=0;
            while(pos<parts.size()) {
                bool found=false;
                for(size_t end=parts.size();end>pos;--end) {
                    std::string cand=pos?"##":"";
                    for(size_t j=pos;j<end;++j) cand+=parts[j];
                    if(bert_vocab.contains(cand)) { sub_ids.push_back(bert_vocab.at(cand).get<int64_t>()); pos=end; found=true; break; }
                }
                if(!found) { sub_ids={unk_id}; break; }
            }
            int k=static_cast<int>(sub_ids.size());
            int total_ph=item.second*2; // interspersed blanks
            int q=total_ph/std::max(1,k), rem=total_ph%std::max(1,k);
            for(int t=0;t<k;++t) {
                if(input_ids.size()>=510) break;
                input_ids.push_back(sub_ids[static_cast<size_t>(t)]);
                token_phone_counts.push_back(q+(t<rem?1:0));
            }
        }
        input_ids.push_back(sep_id);
        token_phone_counts.push_back(2); // closing "_" boundary + blank

        int64_t seq=static_cast<int64_t>(input_ids.size());
        std::vector<int64_t> mask(static_cast<size_t>(seq),1), types(static_cast<size_t>(seq),0);
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto ins=bert.make_input_slots();
        std::vector<std::vector<int32_t>> i32;
        for(size_t i=0;i<bert.in_names.size();++i) {
            const auto &n=bert.in_names[i];
            const auto &vec=(n=="input_ids")?input_ids:(n=="attention_mask")?mask:types;
            ins[i]=OrtModule::make_int_tensor(mem,bert.in_dtypes[i],{1,seq},vec,i32);
        }
        auto outs=bert.run_all(ins);
        std::vector<int64_t> hshape;
        auto h=OrtModule::read_floats(outs[0],&hshape);
        if(hshape.size()<3||hshape[2]!=768) return out;

        int64_t col=0;
        for(size_t tok=0;tok<token_phone_counts.size()&&tok<static_cast<size_t>(seq);++tok) {
            int rep=token_phone_counts[tok];
            for(int r=0;r<rep&&col<total_phones;++r,++col) {
                for(int d=0;d<768;++d) {
                    out[static_cast<size_t>(d*total_phones+col)]=h[tok*768+static_cast<size_t>(d)];
                }
            }
        }
        return out;
    }

public:
    explicit MeloTTSOnnxModel(const json &c):Model(c) {
        std::string dev=c.at("device").get<std::string>();
        require(dev=="cpu"||dev=="cuda"||dev=="metal"||dev=="coreml","TTS_DEVICE_UNSUPPORTED");
        int threads=c.value("threads",2);
        melo.load(env,path("model"),dev,threads);

        auto sj=read_json(path("symbols"));
        // Phone IDs must follow the checkpoint's own symbol list (hps.symbols), exactly as MeloTTS does.
        // symbols.json orders some symbols differently, which shifts every Korean jamo ID by two and
        // makes the speech unintelligible; it is used only for the language and tone maps.
        auto cj=read_json(path("config"));
        const auto &symbols=cj.at("symbols");
        require(symbols.is_array()&&!symbols.empty(),"TTS_MELO_SYMBOLS_MISSING");
        for(size_t i=0;i<symbols.size();++i) sym_to_id[symbols[i].get<std::string>()]=static_cast<int64_t>(i);
        if(cj.contains("data")&&cj["data"].contains("sampling_rate")) sample_rate=cj["data"]["sampling_rate"].get<int>();
        std::string pad_sym=sj.value("pad",std::string("_"));
        pad_id=sym_to_id.count(pad_sym)?sym_to_id.at(pad_sym):0;
        if(sj.contains("language_id_map")&&sj["language_id_map"].contains("KR")) {
            kr_lang_id=sj["language_id_map"]["KR"].get<int64_t>();
        }
        if(sj.contains("language_tone_start_map")&&sj["language_tone_start_map"].contains("KR")) {
            kr_tone_start=sj["language_tone_start_map"]["KR"].get<int64_t>();
        }
        sample_rate=c.value("sampleRate",sample_rate);

        const auto &paths=c.at("paths");
        if(paths.contains("bert")&&paths.at("bert").is_string()&&
           paths.contains("bert_tokenizer")&&paths.at("bert_tokenizer").is_string()) {
            std::string bpath=path("bert");
            std::string tpath=path("bert_tokenizer");
            if(speech_file_exists(bpath)&&speech_file_exists(tpath)) {
                bert.load(env,bpath,dev,threads);
                auto tj=read_json(tpath);
                bert_vocab=tj.at("model").at("vocab");
                has_bert=true;
            }
        }
    }
    ~MeloTTSOnnxModel() override { stop(); }

    json infer(Job &job) override {
        auto text=job.input.at("text").get<std::string>();
        require(!text.empty()&&text.size()<=8192,"TTS_TEXT_LIMIT");
        require(!job.cancelled.load(),"CANCELLED");

        auto phones=korean_text_to_phone_ids(text);
        require(!phones.empty(),"TTS_EMPTY_TOKENS");
        // MeloTTS wraps the sentence in "_" boundary phones before adding blanks.
        std::vector<int64_t> raw_phones;
        raw_phones.reserve(phones.size()+2);
        raw_phones.push_back(pad_id);
        raw_phones.insert(raw_phones.end(),phones.begin(),phones.end());
        raw_phones.push_back(pad_id);

        // Intersperse pad_id (add_blank = true) matching MeloTTS frontend.
        int64_t T=static_cast<int64_t>(raw_phones.size()*2+1);
        std::vector<int64_t> x(static_cast<size_t>(T),pad_id);
        std::vector<int64_t> tone(static_cast<size_t>(T),0);
        std::vector<int64_t> lang(static_cast<size_t>(T),0);
        for(size_t i=0;i<raw_phones.size();++i) {
            x[2*i+1]=raw_phones[i];
            tone[2*i+1]=kr_tone_start;
            lang[2*i+1]=kr_lang_id;
        }

        std::vector<int64_t> x_len{T}, sid{0};
        std::vector<float> bert_zeros(static_cast<size_t>(1024*T),0.0f);
        std::vector<float> ja_bert=compute_korean_bert(text,T);
        std::vector<float> noise_scale{0.6f}, length_scale{1.0f}, noise_scale_w{0.8f}, sdp_ratio{0.2f};

        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto ins=melo.make_input_slots();
        std::vector<std::vector<int32_t>> i32;
        std::vector<std::vector<Ort::Float16_t>> f16;

        auto scalar_shape=[&](size_t idx) -> std::vector<int64_t> {
            return melo.in_shapes[idx].empty()?std::vector<int64_t>{}:std::vector<int64_t>{1};
        };

        for(size_t idx=0;idx<melo.in_names.size();++idx) {
            const auto &name=melo.in_names[idx];
            if(name=="x") ins[idx]=OrtModule::make_int_tensor(mem,melo.in_dtypes[idx],{1,T},x,i32);
            else if(name=="x_lengths") ins[idx]=OrtModule::make_int_tensor(mem,melo.in_dtypes[idx],{1},x_len,i32);
            else if(name=="sid") ins[idx]=OrtModule::make_int_tensor(mem,melo.in_dtypes[idx],{1},sid,i32);
            else if(name=="tone") ins[idx]=OrtModule::make_int_tensor(mem,melo.in_dtypes[idx],{1,T},tone,i32);
            else if(name=="language") ins[idx]=OrtModule::make_int_tensor(mem,melo.in_dtypes[idx],{1,T},lang,i32);
            else if(name=="bert") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],{1,1024,T},bert_zeros,f16);
            else if(name=="ja_bert") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],{1,768,T},ja_bert,f16);
            else if(name=="noise_scale") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],scalar_shape(idx),noise_scale,f16);
            else if(name=="length_scale") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],scalar_shape(idx),length_scale,f16);
            else if(name=="noise_scale_w") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],scalar_shape(idx),noise_scale_w,f16);
            else if(name=="sdp_ratio") ins[idx]=OrtModule::make_float_tensor(mem,melo.in_dtypes[idx],scalar_shape(idx),sdp_ratio,f16);
            else require(false,"TTS_MELO_UNSUPPORTED_INPUT: "+name);
        }

        require(!job.cancelled.load(),"CANCELLED");
        auto outs=melo.run_all(ins);
        require(!outs.empty(),"TTS_INFERENCE_FAILED");
        size_t o_idx=melo.out_idx.count("audio")?melo.out_idx.at("audio"):0;
        auto wav=OrtModule::read_floats(outs[o_idx]);
        require(!wav.empty(),"TTS_EMPTY_WAVEFORM");
        return {{"pcm",encode_pcm(wav.data(),wav.size())},{"sampleRate",sample_rate}};
    }
};

static std::vector<std::string> utf8parts(const std::string &s) {
    std::vector<std::string> out;for(size_t i=0;i<s.size();) {auto c=uint8_t(s[i]);size_t n=c<128?1:(c&0xe0)==0xc0?2:(c&0xf0)==0xe0?3:4;
        require(i+n<=s.size(),"INVALID_UTF8");out.push_back(s.substr(i,n));i+=n;}return out;
}
class EmotionModel final : public Model {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"deskpet"};Ort::Session session{nullptr};
    json vocab;std::vector<std::string> inputNames,outputNames;
public:
    explicit EmotionModel(const json &c):Model(c) {
        std::string dev=c.at("device").get<std::string>();
        require(dev=="cpu"||dev=="cuda"||dev=="metal"||dev=="coreml","EMOTION_DEVICE_UNSUPPORTED");
        int threads=c.value("threads",2);
        session=OrtModule::create_session(env,path("model"),dev,threads);
        auto tokenizer=read_json(path("tokenizer"));vocab=tokenizer.at("model").at("vocab");
        require(tokenizer.at("model").at("type")=="WordPiece","EMOTION_TOKENIZER_UNSUPPORTED");
        Ort::AllocatorWithDefaultOptions allocator;
        for(size_t i=0;i<session.GetInputCount();++i)inputNames.push_back(session.GetInputNameAllocated(i,allocator).get());
        for(size_t i=0;i<session.GetOutputCount();++i)outputNames.push_back(session.GetOutputNameAllocated(i,allocator).get());
    }
    ~EmotionModel(){stop();}
    json infer(Job &job) override {
        auto words=job.input.at("words").get<std::vector<std::string>>();
        std::vector<int64_t> ids{vocab.at("[CLS]")};
        for(const auto &w:words) {
            auto parts=utf8parts(w);std::vector<int64_t> tokens;size_t pos=0;
            if(parts.size()>100){tokens={vocab.at("[UNK]")};pos=parts.size();}
            while(pos<parts.size()) {bool found=false;
                for(size_t end=parts.size();end>pos;--end){std::string candidate=pos?"##":"";for(size_t j=pos;j<end;++j)candidate+=parts[j];
                    if(vocab.contains(candidate)){tokens.push_back(vocab.at(candidate));pos=end;found=true;break;}}
                if(!found){tokens={vocab.at("[UNK]")};break;}
            }for(auto id:tokens){if(ids.size()==127)break;ids.push_back(id);}if(ids.size()==127)break;
        }ids.push_back(vocab.at("[SEP]"));
        std::vector<int64_t> mask(ids.size(),1);ids.resize(128,vocab.at("[PAD]").get<int64_t>());mask.resize(128,0);
        std::vector<int64_t> types(ids.size(),0);int64_t shape[]={1,int64_t(ids.size())};
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);std::vector<Ort::Value> inputs;std::vector<const char *> names,outputs;
        for(auto &name:inputNames){names.push_back(name.c_str());auto &v=name=="input_ids"?ids:name=="attention_mask"?mask:types;
            require(name=="input_ids" || name=="attention_mask" || name=="token_type_ids","EMOTION_INPUT_UNSUPPORTED");
            inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory,v.data(),v.size(),shape,2));}
        for(auto &n:outputNames)outputs.push_back(n.c_str());auto result=session.Run(Ort::RunOptions{nullptr},names.data(),inputs.data(),inputs.size(),outputs.data(),outputs.size());
        require(result[0].GetTensorTypeAndShapeInfo().GetElementCount()==2,"EMOTION_LABEL_MISMATCH");auto logits=result[0].GetTensorData<float>();
        return {{"positive",1.0/(1.0+std::exp(double(logits[0]-logits[1])))}};
    }
};
#endif
}
std::shared_ptr<Model> make_speech_model(const json &c) {
    std::string role=c.at("role"),backend=c.at("backend"),device=c.at("device");
    require(device=="cpu"||device=="cuda"||device=="metal"||device=="coreml","SPEECH_DEVICE_UNSUPPORTED");
    require((role=="stt"&&backend=="sherpa-onnx") ||
            (role=="vad"&&backend=="sherpa-onnx") ||
            (role=="tts"&&backend=="onnxruntime") ||
            (role=="emotion"&&backend=="onnxruntime"),"BACKEND_UNSUPPORTED");
#ifdef DESKPET_SPEECH
    if(role=="stt") return std::make_shared<ZipformerModel>(c);
    if(role=="vad") return std::make_shared<VADModel>(c);
    if(role=="tts") return std::make_shared<MeloTTSOnnxModel>(c);
    if(role=="emotion") return std::make_shared<EmotionModel>(c);
#endif
    throw std::runtime_error("NATIVE_DEPENDENCY_MISSING: "+role);
}
