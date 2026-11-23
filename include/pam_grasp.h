/* PAM grasp stream: /dev/shm/pam_grasp, written by `pam run --live` once per processed frame, read in place by any
 * process on the machine (skillarm scripts, VLA). Same pattern as skillarm's /dev/shm/skillarm_state:
 * fixed little-endian layout, a seqlock per slot, a futex word that is bumped on every publish.
 *
 * Frame: MJCF site `gripperframe`. +x = approach (out of the fingertips), z = jaw closing axis, y = jaw hinge axis.
 * Units: metres, radians. T is gripper <- object, 3x4 row-major [R | p]; the object frame is the grasp centre with
 * its long axis as x (yaw on the desk) and z up.
 *
 * Read: n = head->count; slot = n % slot_count; s = slot base; read seq (must be even and == 2n), copy the fields,
 * read seq again; equal -> consistent. Wait for new data: futex_wait(&head->futex, seen, timeout).
 * source 1 = live (measured in this keyframe's camera; camera->gripper is the fixed MJCF + mount transform, so joint
 * offsets and base calibration cancel), 2 = memory (world memory moved by the current FK; half confidence). */
#pragma once
#include <stdint.h>

#define PAM_GRASP_NAME "/pam_grasp"
#define PAM_GRASP_MAGIC 0x31474150u /* "PAG1" */
#define PAM_GRASP_VERSION 2u
#define PAM_GRASP_SLOTS 16
#define PAM_GRASP_MAX_OBJ 32

typedef struct {
  uint32_t magic, version, slot_count, slot_bytes, max_obj, obj_bytes;
  uint64_t count;        /* @24 newest published n (slot n % slot_count) */
  uint32_t futex;        /* @32 +1 per publish */
  uint32_t writer_pid;   /* @36 */
  int64_t heartbeat_ns;  /* @40 CLOCK_MONOTONIC of the last publish */
  uint32_t epoch;        /* @48 +1 per writer start */
  uint8_t pad[12];
} pam_grasp_head;        /* 64 bytes */

typedef struct {
  uint32_t id;           /* @0 memory object id (O<id>) */
  uint8_t source;        /* @4 1 live, 2 memory */
  uint8_t pad[3];
  float conf;            /* @8 0..1 */
  float age_ms;          /* @12 since the measurement (live) or last sighting (memory) */
  float T[12];           /* @16 gripper <- object, row-major 3x4 */
  float contacts[2][3];  /* @64 the two jaw contacts */
  float approach[3];     /* @88 unit */
  float closing[3];      /* @100 unit, contact 0 -> contact 1 */
  float width;           /* @112 object width between the contacts (m) */
  float open;            /* @116 suggested jaw opening (m) */
  char name[28];         /* @120 NUL-terminated */
  float tcp_target[3];   /* @148 where to put the gripperframe (fixed-jaw tip): contact midpoint - closing * width/2 (v2) */
} pam_grasp_obj;         /* 160 bytes */

typedef struct {
  uint64_t seq;          /* @0 odd while written, else 2n */
  int64_t t_ns;          /* @8 CLOCK_MONOTONIC when published */
  double t_frame;        /* @16 unix seconds of the camera frame */
  uint32_t n_obj;        /* @24 */
  uint32_t pad0;
  float q[6];            /* @32 joints (rad) of that frame */
  uint8_t pad1[8];
  pam_grasp_obj obj[PAM_GRASP_MAX_OBJ]; /* @64 */
} pam_grasp_slot;        /* 64 + 32 * 160 bytes */

/* region = head (64) + PAM_GRASP_SLOTS slots */
