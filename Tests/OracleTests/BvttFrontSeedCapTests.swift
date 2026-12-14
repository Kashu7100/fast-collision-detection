import Foundation
import Metal
import XCTest

final class BvttFrontSeedCapTests: XCTestCase {
    private func runProcess(_ executable: String, _ args: [String]) throws -> (status: Int32, stdout: String, stderr: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        return (
            proc.terminationStatus,
            String(data: outData, encoding: .utf8) ?? "",
            String(data: errData, encoding: .utf8) ?? ""
        )
    }

    func testInitialDepth5SeedCapBoundaryAndOverflowFreeEscalation() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Requires a Metal device")
        }
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("bvtt_seed_cap_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let binPath = tmpDir.appendingPathComponent("bench_bvtt_front").path
        let swiftcArgs: [String] = [
            "swiftc", "-O", "-parse-as-library",
            repoRoot.appendingPathComponent("Sources/fcd-bench/SuiteScenes.swift").path,
            repoRoot.appendingPathComponent("Sources/fcd-bench/BenchInterchange.swift").path,
            repoRoot.appendingPathComponent("baselines/bvtt_front/BvttFrontBaseline.swift").path,
            "-o", binPath
        ]
        let compile = try runProcess("/usr/bin/env", swiftcArgs)
        XCTAssertEqual(compile.status, 0, "swiftc failed: \(compile.stderr)")

        // Scene 0 has a 528-entry depth-5 initial seed: fixed cap 527 must be rejected with exit code 2.
        let under1 = try runProcess(binPath, ["--front-cap", "1", "--max-scenes", "1"])
        XCTAssertEqual(under1.status, 2, "Expected --front-cap 1 to be rejected")
        XCTAssertTrue(under1.stderr.contains("528"), "Expected required seed count 528 in stderr: \(under1.stderr)")

        let under527 = try runProcess(binPath, ["--front-cap", "527", "--max-scenes", "1"])
        XCTAssertEqual(under527.status, 2, "Expected --front-cap 527 to be rejected")
        XCTAssertTrue(under527.stderr.contains("527") && under527.stderr.contains("528"),
                      "Expected 527/528 diagnostic in stderr: \(under527.stderr)")

        // Exact boundary --front-cap 528 fits the depth-5 initial seed without buffer overrun.
        let exact528 = try runProcess(binPath, ["--front-cap", "528", "--max-scenes", "1"])
        XCTAssertEqual(exact528.status, 0, "Expected --front-cap 528 to succeed: \(exact528.stderr)")

        // Under --overflow-free, an undersized starting cap grows to fit the initial seed and escalates cleanly.
        let jsonOut = tmpDir.appendingPathComponent("overflow_free.json").path
        let autoGrow = try runProcess(binPath, ["--front-cap", "1", "--overflow-free", "--max-scenes", "1", "--json", jsonOut])
        XCTAssertEqual(autoGrow.status, 0, "Expected --front-cap 1 --overflow-free to succeed: \(autoGrow.stderr)")
        let jsonData = try Data(contentsOf: URL(fileURLWithPath: jsonOut))
        let parsed = try XCTUnwrap(JSONSerialization.jsonObject(with: jsonData) as? [String: Any])
        XCTAssertEqual(parsed["overflow_scenes"] as? Int, 0)
    }
}
