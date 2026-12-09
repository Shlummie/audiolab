import SwiftUI

@main
struct AudioLabApp: App {
    @State private var model = AudioAppModel.launch()

    var body: some Scene {
        WindowGroup {
            AudioRootView(model: model)
                .preferredColorScheme(.dark)
        }
    }
}
