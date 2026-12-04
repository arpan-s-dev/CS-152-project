pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement {
    repositories {
        maven { url = uri("localrepo") }      // the two libraries fetched for this app (ARCore and its annotations)
        google()
        mavenCentral()
    }
}
rootProject.name = "RoomScout"
include(":core", ":app")
