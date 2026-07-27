import Darwin
import Foundation
import MLX

/// Process physical footprint, the number the engine's memory governor reasons about.
///
/// Measurement rules this exists to support (learned the hard way in this bucket):
///   * the resident floor is read **post-load, never post-run** — a post-run read conflates
///     weights with retained intermediates, over-reading the floor AND collapsing peak − floor;
///   * **one process per declarable number**, or the previous scenario's footprint inflates the
///     next one (observed drifting 4.89 → 6.85 GB inside a single suite);
///   * **Release only** — Debug is unrepresentative.
public enum Footprint {
    public static func physicalBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    public static func gb(_ bytes: UInt64) -> Double { Double(bytes) / 1_073_741_824 }
}
