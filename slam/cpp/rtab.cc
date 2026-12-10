// 원본 RTAB-Map 0.24.2(introlab, BSD-3-Clause)의 객체(위치 추적 · 지도 · ICP · 특징 서명 · 깊이 점구름)를 들고 C 함수로 내보내는 연결부.
// 놓침 · 깊이 다리 · 루프 문턱 · 맡아 둠 같은 판단은 모두 Rust(slam::rtab)가 하고, 여기는 RTAB-Map 함수를 부르기만 한다.
// 위치는 모두 3×4 행 우선 double[12](OpenCV 카메라 · 몸체 → 위치 추적 · 지도 좌표). 함수 안의 C++ 예외는 잡아 적고 failed 로 알린다.
#include <rtabmap/core/CameraModel.h>
#include <rtabmap/core/IMU.h>
#include <rtabmap/core/IMUFilter.h>
#include <rtabmap/core/Memory.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryEvent.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/RegistrationIcp.h>
#include <rtabmap/core/RegistrationVis.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/core/Signature.h>
#include <rtabmap/core/util3d.h>
#include <rtabmap/core/util3d_filtering.h>
#include <rtabmap/utilite/ULogger.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace rtabmap;

// Rtabmap::_mapCorrection(비공개)을 쓰는 손잡이(명시적 인스턴스화는 접근 제한을 받지 않음). 새 지도 · 되돌린 루프에서 지도 보정을 직접 정함
struct MapCorrTag { using type = Transform Rtabmap::*; friend type member(MapCorrTag); };
template <typename Tag, typename Tag::type M> struct Expose { friend typename Tag::type member(Tag) { return M; } };
template struct Expose<MapCorrTag, &Rtabmap::_mapCorrection>;

// 위치 추적 한 번의 결과(Rust slam::rtab::OdomRes 와 같은 배치)
struct OdomRes {
    int32_t ok, lost, features, inliers, has_cov;
    double T[12];
    double cov[36];
};

struct Shim {
    ParametersMap params;
    std::unique_ptr<Odometry> odom;
    std::unique_ptr<RegistrationVis> reloc;
    std::unique_ptr<RegistrationIcp> icp;
    Rtabmap rtabmap;
    // 지금 장면
    cv::Mat bgr, depth;
    CameraModel model;
    SensorData data;
    int frame_id = 0;
    double frame_t = 0;
    cv::Mat good_depth;          // 깊이 다리 기준으로 남긴 장면의 깊이
    OdometryInfo info, pending;  // info = 받아들인 위치 추적 정보(지도 갱신의 속도), pending = 마지막으로 부른 결과
    std::map<int, Signature> refs;    // 다시 잡기 기준 장면(Rust 가 정한 번호)
    std::map<int, LaserScan> scans;   // 깊이 점구름(여기서 매긴 번호)
    int scan_next = 1;
    std::map<int, Transform> lp0;     // 지도 갱신 전 그래프 · 제약(루프를 되돌릴 때)
    std::multimap<int, Link> k0;
    int w0 = 0;                       // 지도 갱신 전 마지막 지도 노드 · 그 노드가 이미 가진 링크(가만히 있으면 이번 갱신이 이 노드에 합쳐짐)
    std::set<int> w0links;
    std::unique_ptr<IMUFilter> imu_filter;
    Transform imu_local;
    std::deque<std::pair<double, IMU>> imu_recent;
    // 다음 지도 노드에 붙일 중력 방향(몸체 → 세계 회전, 위 방향만 의미): IMU 가 없을 때 깊이 수평면으로 잰 것
    cv::Vec4d grav;
    bool has_grav = false;
    bool failed = false;
};

static Transform tf(const double* m) { return Transform(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]); }
static void put(const Transform& T, double* o) {
    const float* d = T.data();
    for (int i = 0; i < 12; ++i) o[i] = d[i];
}
static void put_msg(const std::string& s, char* msg, int cap) {
    if (!msg || cap <= 0) return;
    const size_t n = std::min(s.size(), (size_t)cap - 1);
    std::memcpy(msg, s.data(), n);
    msg[n] = 0;
}

#define GUARD(name, fail, ...)                                          \
    try {                                                               \
        __VA_ARGS__                                                     \
    } catch (const std::exception& e) {                                 \
        std::fprintf(stderr, "rtab: %s: %s\n", name, e.what());        \
        s->failed = true;                                               \
        return fail;                                                    \
    }

// 깊이 사진 → 몸체 축 점구름(4 화소 간격, 0.3–4 m, 5 cm 칸, 이웃 10 점 법선). ICP 시간이 점 수에 비례: 1,500 개 넘으면 고르게 솎음
static LaserScan depth_scan(const cv::Mat& depth, const CameraModel& model) {
    const int dec = 4, max_pts = 1500;
    pcl::PointCloud<pcl::PointXYZ>::Ptr c = util3d::cloudFromDepth(depth, model, dec, 4.0f, 0.3f);
    LaserScan s = util3d::commonFiltering(util3d::laserScanFromPointCloud(*c, model.localTransform()), 1, 0, 0, 0.05f, 10);
    if (s.size() > max_pts) {
        const int k = (s.size() + max_pts - 1) / max_pts;
        cv::Mat d(1, (s.size() + k - 1) / k, s.data().type());
        for (int i = 0; i < d.cols; ++i) s.data().col(i * k).copyTo(d.col(i));
        s = LaserScan(d, 0, 0, s.format(), s.localTransform());
    }
    return s;
}

extern "C" {

// 위치 곱 · 역 · 보간은 RTAB-Map Transform(float, 곱할 때 회전 정규화) 그대로: 깊이 다리 ICP 가 추측의 작은 차이에도 결과가 바뀌어 계산을 원본과 맞춤
void rs_tf_mul(const double* a, const double* b, double* o) {
    const Transform A = tf(a), B = tf(b);
    put(A.isNull() || B.isNull() ? Transform() : A * B, o);
}
void rs_tf_inv(const double* a, double* o) {
    const Transform A = tf(a);
    put(A.isNull() ? A : A.inverse(), o);
}
void rs_tf_interp(const double* a, float t, const double* b, double* o) { put(tf(a).interpolate(t, tf(b)), o); }

// ini 없이 이름 · 값 n 쌍으로 만든다. intermediate · det_rate = Rtabmap/CreateIntermediateNodes · Rtabmap/DetectionRate. 실패하면 NULL
void* rs_new(int n, const char* const* keys, const char* const* vals, int* intermediate, float* det_rate) {
    try {
        ULogger::setType(ULogger::kTypeConsole);
        ULogger::setLevel(ULogger::kWarning);
        auto* s = new Shim;
        for (int i = 0; i < n; ++i) {
            if (Parameters::getDefaultParameters().count(keys[i]) == 0) {
                std::fprintf(stderr, "rtab: 원본 RTAB-Map 에 없는 파라미터 건너뜀: %s\n", keys[i]);
                continue;
            }
            s->params[keys[i]] = vals[i];
        }
        bool im = Parameters::defaultRtabmapCreateIntermediateNodes();
        float dr = Parameters::defaultRtabmapDetectionRate();
        Parameters::parse(s->params, Parameters::kRtabmapCreateIntermediateNodes(), im);
        Parameters::parse(s->params, Parameters::kRtabmapDetectionRate(), dr);
        *intermediate = im;
        *det_rate = dr;
        s->params.erase(Parameters::kRtabmapPublishRAMUsage());
        std::fprintf(stderr, "slam: 원본 RTAB-Map %s, 바꾼 파라미터 %zu 개:", RTABMAP_VERSION, s->params.size());
        for (auto& kv : s->params) std::fprintf(stderr, " %s=%s", kv.first.c_str(), kv.second.c_str());
        std::fprintf(stderr, "\n");
        int mi = Parameters::defaultVisMinInliers();
        Parameters::parse(s->params, Parameters::kVisMinInliers(), mi);
        // 위치 추적: 혼자 '마지막 위치'에서 다시 시작하지 않음(다시 잡기는 Rust 가 함), 맞은 점 15 개면 받음(장면 사이는 추측 위치로 좁혀 맞춰 틀린 짝이 적음)
        ParametersMap op = s->params;
        op[Parameters::kOdomResetCountdown()] = "0";
        op[Parameters::kVisMinInliers()] = std::to_string(std::min(mi, 15));
        s->odom.reset(Odometry::create(op));
        // 다시 잡기: 기준 장면과 지금 장면의 특징점을 직접 맞춤(맞은 점 25 이상)
        ParametersMap rp = s->params;
        rp[Parameters::kVisMinInliers()] = std::to_string(std::max(mi, 25));
        s->reloc.reset(new RegistrationVis(rp));
        // 깊이 ICP(깊이 다리 · 루프 깊이 확인): 점-면(PCL), 점구름은 depth_scan 이 5 cm 칸 · 법선까지 만들어 둠. 고친 양 한계는 Rust 가 봄
        ParametersMap ip;
        ip[Parameters::kIcpStrategy()] = "0";
        ip[Parameters::kIcpPointToPlane()] = "true";
        ip[Parameters::kIcpVoxelSize()] = "0";
        ip[Parameters::kIcpMaxCorrespondenceDistance()] = "0.15";
        ip[Parameters::kIcpMaxTranslation()] = "0";
        ip[Parameters::kIcpMaxRotation()] = "0";
        ip[Parameters::kIcpIterations()] = "15";
        ip[Parameters::kIcpEpsilon()] = "0.0001";
        ip[Parameters::kIcpCorrespondenceRatio()] = "0.2";
        ip[Parameters::kIcpPointToPlaneMinComplexity()] = "0";
        ip[Parameters::kIcpReciprocalCorrespondences()] = "false";
        s->icp.reset(new RegistrationIcp(ip));
        s->rtabmap.init(s->params, "");
        return s;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rs_new: %s\n", e.what());
        return nullptr;
    }
}

void rs_free(void* h) {
    Shim* s = static_cast<Shim*>(h);
    try {
        s->rtabmap.close(false);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rtab: rs_free: %s\n", e.what());
    }
    delete s;
}

// 이 핸들에서 C++ 예외가 난 적이 있는가
int rs_failed(void* h) { return static_cast<Shim*>(h)->failed ? 1 : 0; }

// 위치 추적 · 지도 · 기준 장면 · 점구름을 처음부터
void rs_reset(void* h) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_reset", , {
        s->odom->reset();
        s->rtabmap.resetMemory();
        s->refs.clear();
        s->scans.clear();
        s->good_depth = cv::Mat();
        s->lp0.clear();
        s->k0.clear();
        s->w0 = 0;
        s->w0links.clear();
    })
}

// 이 스레드가 쓴 CPU 시간(ms)
double rs_thread_cpu_ms() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// 지금 장면: 영상(is_rgb 1 = RGB, 0 = BGR, 2 = 회색 1 채널) · 깊이(mm u16, 영상 격자) w×h, 장면 번호 id(1 부터).
// local = 몸체 → 이 카메라 광학 축(3×4, NULL 이면 opticalRotation): 적외선이면 컬러 몸체에서 본 적외선 카메라라 나오는 위치는 컬러 카메라 위치
void rs_frame(void* h, const uint8_t* color, int is_rgb, const uint16_t* depth_mm, int w, int hh, double fx, double fy, double cx, double cy, const double* local, double t, int id) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_frame", , {
        // 장면마다 새 버퍼: 기준 장면 서명 · 깊이 다리 기준이 지난 장면의 사진 · 깊이를 그대로 가리킴(덮어쓰면 다시 잡기가 지금 장면끼리 맞춰짐)
        cv::Mat b;
        if (is_rgb == 2) {
            b = cv::Mat(hh, w, CV_8UC1, const_cast<uint8_t*>(color)).clone();
        } else {
            cv::Mat c(hh, w, CV_8UC3, const_cast<uint8_t*>(color));
            if (is_rgb) cv::cvtColor(c, b, cv::COLOR_RGB2BGR);
            else b = c.clone();
        }
        s->bgr = b;
        s->depth = cv::Mat(hh, w, CV_16UC1, const_cast<uint16_t*>(depth_mm)).clone();
        s->model = CameraModel(fx, fy, cx, cy, local ? tf(local) : CameraModel::opticalRotation(), 0, s->bgr.size());
        s->data = SensorData(s->bgr, s->depth, s->model, id, t);
        s->frame_id = id;
        s->frame_t = t;
    })
}

// 지금 장면으로 위치 추적 한 번(결과는 rs_odom_accept 를 불러야 지도 갱신 속도로 씀)
void rs_odom(void* h, OdomRes* o) {
    Shim* s = static_cast<Shim*>(h);
    std::memset(o, 0, sizeof *o);
    GUARD("rs_odom", , {
        s->pending = OdometryInfo();
        const Transform p = s->odom->process(s->data, &s->pending);
        o->ok = !p.isNull();
        if (o->ok) put(p, o->T);
        o->lost = s->pending.lost;
        o->features = s->pending.features;
        o->inliers = s->pending.reg.inliers;
        const cv::Mat& c = s->pending.reg.covariance;
        o->has_cov = !c.empty();
        if (o->has_cov)
            for (int i = 0; i < 36; ++i) o->cov[i] = c.at<double>(i / 6, i % 6);
    })
}

void rs_odom_accept(void* h) { static_cast<Shim*>(h)->info = static_cast<Shim*>(h)->pending; }

void rs_odom_reset(void* h, const double* T) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_odom_reset", , { s->odom->reset(tf(T)); })
}

void rs_odom_pose(void* h, double* T) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_odom_pose", , { put(s->odom->getPose(), T); })
}

// 지금 장면 깊이를 깊이 다리 기준으로 남김 · 버림
void rs_keep_good(void* h) { static_cast<Shim*>(h)->good_depth = static_cast<Shim*>(h)->depth; }
void rs_drop_good(void* h) { static_cast<Shim*>(h)->good_depth = cv::Mat(); }

// 깊이 점구름을 만들어 번호를 돌려줌(good = 남긴 기준 장면 깊이, 아니면 지금 장면). 실패하면 0
int rs_scan(void* h, int good) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_scan", 0, {
        const int id = s->scan_next++;
        s->scans[id] = depth_scan(good ? s->good_depth : s->depth, s->model);
        return id;
    })
}

void rs_scan_free(void* h, int id) { static_cast<Shim*>(h)->scans.erase(id); }

// 점구름 점 수, buf 에 cap 점까지 점마다 x y z nx ny nz(법선이 없으면 NaN)
int rs_scan_points(void* h, int id, float* buf, int cap) {
    Shim* s = static_cast<Shim*>(h);
    auto it = s->scans.find(id);
    if (it == s->scans.end()) return 0;
    const LaserScan& sc = it->second;
    const int no = sc.getNormalsOffset();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < sc.size() && i < cap; ++i) {
        const float* p = sc.data().ptr<float>(0, i);
        float* o = buf + 6 * i;
        o[0] = p[0], o[1] = p[1], o[2] = p[2];
        for (int k = 0; k < 3; ++k) o[3 + k] = no >= 0 ? p[no + k] : nan;
    }
    return sc.size();
}

// 점구름 from → to 점-면 ICP(추측 G). 맞으면 1 과 T, 아니면 0 과 msg(까닭)
int rs_icp(void* h, int from, int to, const double* G, double* T, float* inl, float* cplx, char* msg, int cap) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_icp", 0, {
        SensorData fa, fb;
        fa.setLaserScan(s->scans.at(from));
        fb.setLaserScan(s->scans.at(to));
        RegistrationInfo ri;
        const Transform R = s->icp->computeTransformation(fa, fb, tf(G), &ri);
        *inl = ri.icpInliersRatio;
        *cplx = ri.icpStructuralComplexity;
        put_msg(ri.rejectedMsg, msg, cap);
        if (R.isNull()) return 0;
        put(R, T);
        return 1;
    })
}

// 다시 잡기 기준 장면: 지금 장면에서 특징 서명을 만들어 key 로 둠 · 지움
void rs_ref_add(void* h, int key) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_ref_add", , { s->refs.erase(key), s->refs.emplace(key, Signature(SensorData(s->bgr, s->depth, s->model, s->frame_id, s->frame_t))); })
}
void rs_ref_drop(void* h, int key) { static_cast<Shim*>(h)->refs.erase(key); }

// 기준 장면 key → 지금 장면 특징 맞춤(지금 사진에서 특징을 새로 뽑음). 맞으면 1 과 옮김 · 맞은 점 · 공분산, 아니면 0 과 msg
int rs_reloc(void* h, int key, double* T, int* inliers, double* cov, char* msg, int cap) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_reloc", 0, {
        Signature cur(SensorData(s->bgr, s->depth, s->model, s->frame_id, s->frame_t));
        RegistrationInfo ri;
        const Transform R = s->reloc->computeTransformationMod(s->refs.at(key), cur, Transform(), &ri);
        put_msg(ri.rejectedMsg, msg, cap);
        if (R.isNull()) return 0;
        put(R, T);
        *inliers = ri.inliers;
        for (int i = 0; i < 36; ++i) cov[i] = ri.covariance.empty() ? 0.0 : ri.covariance.at<double>(i / 6, i % 6);
        return 1;
    })
}

// 지도 갱신 전 그래프 · 제약을 적어 둠(rs_revert 가 씀)
void rs_snapshot(void* h) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_snapshot", , {
        s->lp0 = s->rtabmap.getLocalOptimizedPoses();
        s->k0 = s->rtabmap.getLocalConstraints();
        const Signature* w = s->rtabmap.getMemory()->getLastWorkingSignature(false);
        s->w0 = w ? w->id() : 0;
        s->w0links.clear();
        if (w)
            for (const auto& kv : w->getLinks()) s->w0links.insert(kv.first);
    })
}

// 지금 장면으로 지도 갱신. pose = 위치 추적 위치(has_pose 0 이면 놓침), cov = 링크 공분산 6×6(NULL 이면 없음), node 0 = 중간 장면(지도 노드 아님).
// 지도 노드면 장면 시각과 0.05 초 안의 가장 가까운 IMU 를 붙임
void rs_process(void* h, int has_pose, const double* pose, const double* cov, int node) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_process", , {
        if (!node) {
            s->data.setId(-1);
            s->data.setFeatures(std::vector<cv::KeyPoint>(), std::vector<cv::Point3f>(), cv::Mat());
        }
        if (!s->imu_recent.empty()) {
            const double t = s->frame_t;
            auto best = std::min_element(s->imu_recent.begin(), s->imu_recent.end(),
                                         [&](const auto& a, const auto& b) { return std::abs(a.first - t) < std::abs(b.first - t); });
            if (std::abs(best->first - t) < 0.05) s->data.setIMU(best->second);
        } else if (s->has_grav && node) {
            // IMU 꼴로 붙이면 Memory 가 노드에 중력 링크(Link::kGravity)를 만들고 GTSAM 이 attitude 로 씀(Optimizer/GravitySigma)
            s->data.setIMU(IMU(s->grav, cv::Mat::eye(3, 3, CV_64FC1) * 1e-3, cv::Vec3d(), cv::Mat(), cv::Vec3d(), cv::Mat(), Transform::getIdentity()));
        }
        s->has_grav = false;
        cv::Mat c;
        if (cov) {
            c = cv::Mat(6, 6, CV_64FC1);
            for (int i = 0; i < 36; ++i) c.at<double>(i / 6, i % 6) = cov[i];
        }
        OdometryEvent e(SensorData(), Transform(), s->info);
        s->rtabmap.process(s->data, has_pose ? tf(pose) : Transform(), c, e.velocity());
    })
}

int rs_last_id(void* h) { return static_cast<Shim*>(h)->rtabmap.getLastLocationId(); }
int rs_loop_id(void* h) { return static_cast<Shim*>(h)->rtabmap.getLoopClosureId(); }

// 마지막 지도 갱신 통계: 근처 링크 노드 · 루프 맞은 점
void rs_stats(void* h, float* prox, float* loop_inl) {
    const auto& sd = static_cast<Shim*>(h)->rtabmap.getStatistics().data();
    auto st = [&](const std::string& k) { auto i = sd.find(k); return i == sd.end() ? 0.f : i->second; };
    *prox = st(Statistics::kProximitySpace_last_detection_id());
    *loop_inl = st(Statistics::kLoopVisual_inliers());
}

// 지도 보정(지도 ← 위치 추적). 없으면 0
int rs_map_corr(void* h, double* T) {
    const Transform C = static_cast<Shim*>(h)->rtabmap.getMapCorrection();
    if (C.isNull()) return 0;
    put(C, T);
    return 1;
}

// 새 지도(지도 보정 = 단위 행렬). 새 지도 번호(모르면 -1)
int rs_new_map(void* h) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_new_map", -1, {
        const int id = s->rtabmap.triggerNewMap();
        s->rtabmap.*member(MapCorrTag()) = Transform::getIdentity();
        return id;
    })
}

// 지금 그래프 노드(지도 좌표): cap 개까지 채우고 전체 개수를 돌려줌(번호 순)
int rs_poses(void* h, int* ids, double* T, int cap) {
    const auto& lp = static_cast<Shim*>(h)->rtabmap.getLocalOptimizedPoses();
    int i = 0;
    for (const auto& [id, P] : lp) {
        if (i < cap) ids[i] = id, put(P, T + 12 * i);
        ++i;
    }
    return i;
}

// 노드 시각. 노드가 없으면 0
int rs_stamp(void* h, int id, double* t) {
    const Signature* sg = static_cast<Shim*>(h)->rtabmap.getMemory()->getSignature(id);
    if (!sg) return 0;
    *t = sg->getStamp();
    return 1;
}

// 노드 from 에서 to 로 가는 링크의 옮김. 없으면 0
int rs_link(void* h, int from, int to, double* T) {
    const Signature* sg = static_cast<Shim*>(h)->rtabmap.getMemory()->getSignature(from);
    if (!sg) return 0;
    auto li = sg->getLinks().find(to);
    if (li == sg->getLinks().end()) return 0;
    put(li->second.transform(), T);
    return 1;
}

// 지금 지도 노드: 가만히 들고 있으면 RTAB-Map 이 새 노드를 앞 노드에 합쳐 버리고 앞 노드가 남음(루프 링크도 그 노드에 붙음).
// 마지막 번호(rs_last_id)는 버려진 새 노드일 수 있음. 없으면 0
int rs_working_id(void* h) {
    const Signature* s = static_cast<Shim*>(h)->rtabmap.getMemory()->getLastWorkingSignature(false);
    return s ? s->id() : 0;
}

// 루프 되돌림: 노드 cur 에 붙은 루프 · 근처 링크를 지우고 그래프 · 지도 보정을 갱신 전(rs_snapshot, C0)으로(cur 은 이웃 링크로 이어 붙임).
// cur 이 앞 노드에 합쳐진 노드면 그 노드가 갱신 전에 가진 링크는 남김. cur 이 노드로 남지 않았으면(조금만 움직여 RTAB-Map 이 지움) 그래프 · 지도 보정만 되돌림
static void revert(Shim* s, int cur, const double* C0) {
    {
        Memory* mem = const_cast<Memory*>(s->rtabmap.getMemory());
        std::multimap<int, Link> k1 = s->k0;
        std::map<int, Transform> p1 = s->lp0;
        const Transform C = tf(C0);
        if (const Signature* sc = mem->getSignature(cur)) {
            std::vector<int> drop;
            for (const auto& [o, l] : sc->getLinks()) {
                if (l.type() == Link::kNeighbor || l.type() == Link::kNeighborMerged) {
                    if (s->lp0.count(o)) k1.insert(std::make_pair(o, l.inverse()));
                } else if (o != cur && !(cur == s->w0 && s->w0links.count(o))) {
                    drop.push_back(o);
                }
            }
            for (int o : drop) mem->removeLink(cur, o);
            p1[cur] = C * sc->getPose();
        }
        s->rtabmap.setOptimizedPoses(p1, k1);
        s->rtabmap.*member(MapCorrTag()) = C;
    }
}

void rs_revert(void* h, int cur, const double* C0) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_revert", , { revert(s, cur, C0); })
}

// IMU 켜기: r_ci = IMU → OpenCV 카메라 회전(3×3 행 우선, Kalibr T_cam_imu)
void rs_set_imu(void* h, const double* m) {
    Shim* s = static_cast<Shim*>(h);
    GUARD("rs_set_imu", , {
        s->imu_local = CameraModel::opticalRotation() * Transform(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0);
        s->imu_filter.reset(IMUFilter::create(IMUFilter::kComplementaryFilter, s->params));
        std::fprintf(stderr, "slam: IMU → 원본 Odometry(상보 필터 자세, 몸체 → IMU %s)\n", s->imu_local.prettyPrint().c_str());
    })
}

// IMU 표본 하나(t = 카메라 시계 초, 자이로 rad/s, 가속도 m/s², IMU 축)를 상보 필터와 위치 추적에. 장면보다 먼저, 시각 순서대로. 넣었으면 1
int rs_imu(void* h, double t, double gx, double gy, double gz, double ax, double ay, double az) {
    Shim* s = static_cast<Shim*>(h);
    try {
        s->imu_filter->update(gx, gy, gz, ax, ay, az, t);
        cv::Vec4d q;
        s->imu_filter->getOrientation(q[0], q[1], q[2], q[3]);
        const cv::Mat cov = cv::Mat::eye(3, 3, CV_64FC1) * 1e-4;
        IMU imu(q, cv::Mat(), cv::Vec3d(gx, gy, gz), cov, cv::Vec3d(ax, ay, az), cov, s->imu_local);
        SensorData d(imu, 0, t);
        s->odom->process(d);
        s->imu_recent.emplace_back(t, imu);
        if (s->imu_recent.size() > 64) s->imu_recent.pop_front();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rs_imu: %s\n", e.what());
        return 0;
    }
}

// 다음 지도 노드의 중력 방향(쿼터니언 x y z w, 몸체 → 세계): 깊이 수평면으로 잰 것
void rs_gravity(void* h, const double* q) {
    Shim* s = static_cast<Shim*>(h);
    s->grav = cv::Vec4d(q[0], q[1], q[2], q[3]);
    s->has_grav = true;
}

// IMU 상보 필터가 본 몸체 방향(필터 세계 좌표, 회전만)
void rs_imu_body(void* h, double* T) {
    Shim* s = static_cast<Shim*>(h);
    double qx, qy, qz, qw;
    s->imu_filter->getOrientation(qx, qy, qz, qw);
    put((Transform(0, 0, 0, (float)qx, (float)qy, (float)qz, (float)qw) * s->imu_local.inverse()).rotation(), T);
}
}
