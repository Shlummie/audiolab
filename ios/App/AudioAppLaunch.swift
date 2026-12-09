import Foundation

extension AudioAppModel {
    /// The app as launched: the real microphone, or demo sound when a launch option asks for it or the app is
    /// hosting unit tests (no permission prompts, no sound on CI).
    static func launch(defaults: UserDefaults = .standard,
                       environment: [String: String] = ProcessInfo.processInfo.environment) -> AudioAppModel {
        if defaults.bool(forKey: LaunchKey.reset), let domain = Bundle.main.bundleIdentifier {
            defaults.removePersistentDomain(forName: domain)
        }
        let hostingUnitTests = environment["XCTestConfigurationFilePath"] != nil
        let demo = defaults.bool(forKey: LaunchKey.synthetic) || hostingUnitTests
        let preferences = AudioPreferences(defaults: defaults)
        let engine = AudioEngine(preferences: preferences,
                                 permission: AudioMicPermission(),
                                 forceDemo: demo,
                                 makeMicrophone: { AudioMicBackend() },
                                 makeDemo: { AudioDemoBackend() })
        return AudioAppModel(engine: engine, preferences: preferences)
    }
}
